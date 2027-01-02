"""Optional chart-aligned ONNX models for independent tests.

The local bundle has fixed sibling filenames and SHA-256 pins. Only cropped pixels
and relative chart geometry enter these classifiers. Local fixed-letter strip
checks supplement the network. No score input, general OCR, stored decision,
user training library or label lookup is used in this path.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np
from PIL import Image

import calibrate
import detector
import slide_review
import tail_feedback
from native_review import _complete, _confirm_native

SCHEMA = 'NoteScope/Temporal-1'
SHAPES = {
    'ribbon': ([(39, 3, 48, 108)], [(5,), (39,), (39, 5), (39, 4), (39, 4)]),
    'strike': ([(13, 3, 104, 80), (13, 5)], [(6,), (13,), (13, 6), (13, 4), (5,), (3,)]),
    'bloom': ([(13, 2, 3, 64, 80)], [(13, 4), (13, 4), (13, 5)]),
    'rim': ([(13, 3, 16, 80)], [(13, 4), (13, 4), (13, 4)]),
    'contact': ([(13, 3, 104, 80)], [(13, 6), (13, 4), (13, 6), (13, 5), (13, 3)]),
    'motion': ([(13, 3, 104, 80), (13, 5)], [(7,), (13, 7), (13, 4), (3,), (13, 7)]),
    'glyph': ([(3, 56, 112)], [(6,)]),
    'impact': ([(13, 3, 104, 80), (13, 5)], [(6,), (13,), (13, 4), (3,)]),
    'feedback': ([(13, 3, 96, 64), (13, 4)], [(6,), (13, 4), (13, 3), (13, 2)]),
    'timing': ([(3, 64, 64)], [(3,)]),
    'sequence': ([(13, 3, 56, 72), (13, 4)], [(6,), (13, 6), (13, 2)]),
    'strip': ([(3, 48, 108)], [(4,)]),
    'arrival': ([(39, 3, 48, 108)], [(39, 5), (39, 4), (39, 4)]),
}
STRIP_CLASSES = ('CRITICAL_PERFECT', 'GREAT', 'GOOD', 'UNCERTAIN')
TRACK_MIN = .55
LETTER_MIN = .72
VOTE_MIN = .93
STRIP_MIN = .95


def _digest(path):
    value = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def _sibling(path):
    if (not path.is_file() or path.is_symlink() or
            path.resolve().parent != path.parent.resolve()):
        raise ValueError('连续帧模型需要同目录中的本地普通文件。')
    return path


def _probability(logits):
    if not np.isfinite(logits).all():
        raise ValueError('连续帧模型输出包含无效数值。')
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, path, kind, digest, judge_id, provider):
        import onnxruntime as ort
        self.kind = kind
        self.digest = _digest(_sibling(path))
        if self.digest != digest:
            raise ValueError('连续帧权重与模型清单不一致。')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ['CPUExecutionProvider']
        if provider == 'CUDAExecutionProvider':
            providers.insert(0, provider)
        # Bytes prevent implicit loading of external tensors alongside a sidecar.
        self.net = ort.InferenceSession(path.read_bytes(), options, providers=providers)
        self.provider = self.net.get_providers()[0]
        meta = self.net.get_modelmeta().custom_metadata_map
        if (meta.get('notescope.schema'), meta.get('notescope.kind'), meta.get('notescope.judge')) != (SCHEMA, kind, judge_id):
            raise ValueError('连续帧权重与判定字检测器不匹配。')
        ins, outs = self.net.get_inputs(), self.net.get_outputs()
        for tensors, shapes in zip((ins, outs), SHAPES[kind]):
            if len(tensors) != len(shapes):
                raise ValueError('连续帧模型输入输出数量不符。')
            for tensor, shape in zip(tensors, shapes):
                if (tensor.type != 'tensor(float)' or tuple(tensor.shape[1:]) != shape or
                        isinstance(tensor.shape[0], int)):
                    raise ValueError('连续帧模型张量格式不符。')
        self.names = [t.name for t in ins]
        self(*[np.zeros((1, *shape), np.float32) for shape in SHAPES[kind][0]])

    def __call__(self, *inputs):
        values = self.net.run(None, dict(zip(self.names, inputs)))
        for data, shape in zip(values, SHAPES[self.kind][1]):
            if tuple(data.shape) != (len(inputs[0]), *shape):
                raise ValueError('连续帧推理返回了错误的尺寸。')
        return tuple(_probability(raw) for raw in values)


def attach(net, filename):
    """Do nothing for an existing single YOLO file. Never combine unpaired weights."""
    path = Path(filename)
    manifest = path.with_suffix('.bundle.json')
    if not manifest.exists():
        return
    config = json.loads(_sibling(manifest).read_text('utf-8-sig'))
    if config.get('schema') != SCHEMA or config.get('judge') != net.model_id:
        raise ValueError('连续帧清单与当前判定字模型不匹配，请使用同一批导出文件。')
    if not config.get('sequence'):
        raise ValueError('连续帧清单缺少主分类器。')
    if ('impact' in config or 'glyph' in config) and not {'impact','glyph','timing'} <= set(config):
        raise ValueError('新击打判别需要同时提供时间、字形和击打模型。')
    if 'motion' in config and 'impact' not in config:
        raise ValueError('动作复核需要同批击打模型。')
    if 'contact' in config and 'motion' not in config:
        raise ValueError('连续击打复核需要同批动作和击打模型。')
    if 'rim' in config and not {'contact', 'feedback'} <= set(config):
        raise ValueError('外圈灯光复核需要同批连打与判定反馈模型。')
    if 'strike' in config and 'rim' not in config:
        raise ValueError('击打起点复核需要同批外圈灯光模型。')
    if 'ribbon' in config and 'arrival' not in config:
        raise ValueError('轨道消失和判定条复核需要同批星星到达模型。')
    if 'arrival' in config and 'strip' not in config:
        raise ValueError('星星到达判别需要同时提供滑尾判定条模型。')
    models = {}
    for kind in SHAPES:
        if kind in config:
            models[kind] = Model(path.with_suffix('.' + kind + '.onnx'), kind, config[kind],
                                 net.model_id, net.provider)
    net.temporal = models
    net.temporal_info = {k: dict(sha256=v.digest, provider=v.provider) for k, v in models.items()}


def neighbors(rows):
    lanes = {}
    for r in rows:
        slide = 'slide' in r
        key = slide, r['label']
        lanes.setdefault(key, []).append(r)
    spans = {}
    for lane in lanes.values():
        lane.sort(key=lambda r: r['q'])
        for k, r in enumerate(lane):
            a = lane[k-1]['q'] - r['q'] if k else -math.inf
            b = lane[k+1]['q'] - r['q'] if k+1 < len(lane) else math.inf
            for other in r.get('nearby', ()):
                dt = other['q'] - r['q']
                if dt < 0:
                    a = max(a, dt)
                elif dt > 0:
                    b = min(b, dt)
            spans[r['i']] = a, b
    return spans


def geometry(r, span):
    a, b = max(-.5, span[0]), min(.5, span[1])
    touch = float(r['kind'] == 'TOUCH' or r['label'][:1] in 'ABCDE')
    return [[k / 6., min(1., max(-1., (k/30. - a - .13)*6.5)),
             min(1., max(-1., (b - k/30.)*6.5)), touch] for k in range(-3, 10)]


def _tensor(img, size):
    return np.asarray(img.resize(size, Image.Resampling.BOX), dtype=np.uint8).transpose(2, 0, 1)


def _batch(images):
    return np.ascontiguousarray(np.stack(images), dtype=np.float32) / 255.


def _uncertain(r, reason):
    return dict(noteId=r['i'], grade='UNCERTAIN', reason=reason)


def _best_run(indices, times, max_gap=.071):
    runs = []
    for k in indices:
        if not runs or times[k] - times[runs[-1][-1]] > max_gap:
            runs.append([k])
        elif times[k] > times[runs[-1][-1]] + .0001:
            runs[-1].append(k)
    return max(runs, key=lambda x: (times[x[-1]] - times[x[0]], len(x)), default=[])


def read_sequence(r, span, times, votes, letters, support, find, fps):
    """A track needs a grade, independent frame evidence, and a distinct onset."""
    c = int(votes.argmax())
    score = float(votes[c])
    trace = dict(votes=[round(float(p), 5) for p in votes], letter=letters.argmax(1).tolist(),
                 confidence=[round(float(p), 4) for p in letters.max(1)],
                 support=[round(float(p), 4) for p in support])
    detections = []
    def reject(why):
        return _uncertain(r, why), detections, trace
    if c >= len(detector.CLASSES) or score < VOTE_MIN:
        return reject('连续帧无法确认判定字')
    grade = detector.CLASSES[c]
    loss = calibrate.loss(r['kind'], grade)
    a, b = span
    if fps < 15 or min(-a, b) < .069:
        return reject('帧率或同键间隔不足以分开两次判定')
    dt = np.asarray(times) - r['q']
    strong = (letters[:, c] >= LETTER_MIN) & (support >= TRACK_MIN)
    # The letter head and the membership head answer different questions.
    # A partially hidden glyph can interrupt membership even though the grade
    # on either side is identical. Bridge only high-quality letter readings.
    extra = (letters[:, c] >= .91) & (support >= .25)
    ok = strong | extra
    ok &= (dt >= max(-.12, a+.019)) & (dt <= min(.305, b+.044))
    run = _best_run(np.flatnonzero(ok).tolist(), times)
    if (len(run)==1 and c in (2,3) and score>.979 and strong[run[0]]):
        detections.extend(dict(hit,frame=run[0]+1) for hit in find(run[0]))
    if len(run) < 2 or not strong[run].any():
        return reject('缺少两帧独立、相互一致的证据')
    duration = times[run[-1]] - times[run[0]]
    short = len(run) == 2
    if (duration < .72/fps-.001 or (short and (score < .96 or
            min(letters[run, c]) < .91 or min(support[run]) < .48))):
        return reject('两次观测太近，无法独立确认')
    start = float(times[run[0]])
    # A fast following hit can already be present at this note's nominal
    # time. Do not attribute its clearer word to the earlier, shorter hit.
    early_green = c==3 and b<.22 and -.035<=dt[run[0]]<min(.098,b-.027)
    if early_green and (r['kind']!='TAP' or not .088<=b<.130 or len(run)<3 or
                        score<.975 or r.get('rivals')):
        return reject('早绿可能属于紧随的下一颗')
    after_word = None
    prior = letters[:run[0], :5]
    if loss and b < .215 and len(prior) >= 2:
        competing = (prior > .88) & (support[:run[0], None] > .48)
        competing[:, c] = False
        if competing.sum(0).max() >= 2:
            if (r['kind']=='TAP' and not r.get('rivals') and -.24<a<-.123
                    and competing.sum(0).argmax()==0 and .056<dt[run[0]]<.145
                    and c==2 and score>=.96 and len(run)>=3):
                after_word = detector.CLASSES[0]
            else:
                return reject('连打中先出现另一条有效判定')
    if (dt[run[0]] > b-.022 or (c == 4 and (a > -.12 or b < .25 or dt[run[0]] < .082 or dt[run[0]]-a < .258 or
                           b-dt[run[0]]<.086))):
        return reject('判定可能来自相邻击打')
    needs_transition = (c==3 and -.26<a<=-.088 and run[0]==0 and score>=.96 and
                        -.14 < dt[run[0]] <= -.069 and len(run)>=3 and dt[run[-1]]>-.012)
    early_word = False
    if a > -.26 and (run[0] == 0 or np.all(letters[:run[0], c] > .70)):
        # Only a new membership peak extending past the preceding effect
        # can separate two identical grades. A TAP/BREAK pair stays strict.
        reset = (run[0] > 0 and a <= -.13 and not r.get('rivals')
                 and np.min(support[:run[0]]) < .23 and np.max(support[run]) > .87
                 and dt[run[-1]]-a >= .237 and score >= .973)
        cp_peak = (c==0 and run[0]>0 and a<=-.106 and not r.get('rivals') and score>=.975
                   and dt[run[-1]]-a>=.182 and len(run)>=3 and np.min(support[:run[0]])<.21
                   and np.max(support[run])>.88 and -.05<=dt[run[0]]<.089)
        if not reset and not cp_peak and not needs_transition:
            if (c==2 and r['kind']=='TAP' and -.24<a<=-.088 and dt[run[0]]<-.026 and
                    run[0]<=1 and score>.958 and len(run)>=3 and not r.get('rivals')):
                early_word = True
            else:
                return reject('同键判定字未见分离')
    if r.get('rivals') and loss and not needs_transition and (dt[run[0]] < -.08 or dt[run[0]] > .105):
        return reject('普通键与绝赞连打的判定归属不清')
    if (c in (0, 1) and dt[run[0]] > .192) or (c in (2, 3) and dt[run[0]] > .236):
        return reject('字形出现过晚，无法归属本颗')
    if np.any((letters[run[0]:run[-1]+1, :5].max(1) >= .78) &
              (letters[run[0]:run[-1]+1, :5].argmax(1) != c)):
        return reject('同一条判定轨迹中出现不同等级')
    if c==4 and a>-.32 and (a>-.12 or run[0]<4):
        return reject('延迟 MISS 与前一颗间距不足')
    candidates = sorted(run, key=lambda k: -float(letters[k, c] * support[k]))
    target = None
    anchors = []
    # Check an actual detector box before accepting any score loss. No hidden
    # letters, hand movement, or button colour can certify a loss by itself.
    multiple = short or early_word or after_word is not None or needs_transition or (c==4 and min(-a,b)<.32)
    for k in candidates[:4 if loss or short else 1]:
        hits = [dict(v, frame=k+1) for v in find(k)]
        detections.extend(hits)
        if any(h.get('ambiguous') and h['score'] >= .67 for h in hits):
            return reject('同帧判定框含有冲突类别')
        central = [h for h in hits if _complete(h) and h['score'] >= .67]
        if len(central) > 1 or any(h['grade'] != grade for h in central):
            return reject('判定框与连续帧等级冲突')
        if central and central[0]['score'] >= .80:
            anchors.append(central[0])
            target = max(anchors, key=lambda h: h['score'])
            if not multiple:
                break
    if multiple and (len(anchors) < 2 or detector.overlap(anchors[0]['box'], anchors[1]['box']) < .40):
        return reject('短判定缺少两个重合文字框')
    if target is None and (loss or score < .975 or len(run) < 3 or max(letters[run, c]) < .95):
        return reject('缺少清晰文字框或连续强证据')
    pick = target['frame'] if target else candidates[0]+1
    vote = dict(noteId=r['i'], grade=grade, frame=pick, score=round(score, 5),
                onset=start, track=[k+1 for k in run], source='sequence')
    if after_word:
        vote['after_word'] = after_word
    if early_word:
        vote['early_word'] = True
    if needs_transition:
        vote['needs_transition'] = True
    if target:
        vote.update(box=target['box'], box_score=target['score'])
    if early_green:
        trace['_good_pair'] = vote
        return reject('早绿可能属于紧随的下一颗')
    return vote, detections, trace


def direction(meta):
    """Return the direction of the final segment relative to the cabinet edge."""
    route = meta.get('route', '').replace('W','w')
    parts = re.findall(r'(pp|qq|[-pvqsz<>^wV])([1-8]{1,2})', route)
    if not parts or not meta.get('start'):
        return None
    tag, code = parts[-1]
    finish = int(code[-1])
    start = int(parts[-2][1][-1]) if len(parts) > 1 else int(meta['start'])
    if tag == 'V':
        tag, start = '-', int(code[0])
    if tag == '-':
        return ((start - finish) % 8)*22.5 or 90
    if tag == '^':
        return 1 if (start - finish) % 8 <= 4 else -1
    if tag in '<>':
        return -1 if (tag == '>') == (start in (1, 2, 7, 8)) else 1
    if tag in ('pp', 'qq'):
        # The last tangent of a double loop depends on its endpoint. The
        # opposite loop mirrors the reading angle across the radial axis.
        delta = (start-finish) % 8 if tag=='pp' else (finish-start) % 8
        angle = (90, 52, 67, 80, 90, 90, 57, 23)[delta]
        return angle if tag=='pp' else 180-angle
    return dict(p=65, q=115, s=110, z=70, w=0).get(tag, 90)


@lru_cache(maxsize=64)
def _strip_map(side, key, angle):
    radius = .454
    theta = math.pi/4 * (key-.5)
    if angle not in (-1, 0, 1):
        a = theta + math.radians(angle)
        dx, dy = math.cos(a), math.sin(a)
        step = side * radius * .97/180
        x = side * (.5 + radius * (.99*math.sin(theta) - .07*dx))
        y = side * (.5 - radius * (.99*math.cos(theta) + .07*dy))
        return (step*dx, -step*dy, x+step*40*dy, step*dy, step*dx, y-step*40*dx)
    # WiFi is centered on its endpoint. Curves are straightened in reading order.
    u, v = np.meshgrid(np.linspace(-.07, .90, 180), np.linspace(-.215, .215, 80))
    if not angle:
        u -= .415
    a = theta + u*(angle or 1)
    r = .979-v*(angle or 1)
    x = np.rint(side*(.5+radius*r*np.sin(a))).astype(np.int32)
    y = np.rint(side*(.5-radius*r*np.cos(a))).astype(np.int32)
    rect = (int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1)
    return rect, y-rect[1], x-rect[0]


def strip(img, r):
    mapping = _strip_map(img.width, int(r['label']), r['angle'])
    if len(mapping) == 6:
        return img.transform((180, 80), Image.Transform.AFFINE, mapping, Image.Resampling.BILINEAR)
    rect, y, x = mapping
    return Image.fromarray(np.asarray(img.crop(rect))[y, x])


def read_strip(r, times, probs, span, fps):
    trace = dict(letter=probs.argmax(1).tolist(), confidence=[round(float(v), 5) for v in probs.max(1)])
    def reject(why):
        return _uncertain(r, why), [], trace
    if r['slide'].get('stack_ids') or min(-span[0], span[1]) < .40:
        return reject('多条滑尾的判定可能重叠')
    if fps < 15:
        return reject('滑尾帧率不足')
    # Multiple confident ribbons in the same window need a separate review.
    eligible = np.flatnonzero(probs[:, :3].max(1) >= STRIP_MIN)
    grades = {int(probs[k].argmax()) for k in eligible}
    if len(grades) != 1:
        return reject('判定条缺失或出现不同等级')
    c = next(iter(grades))
    candidates = eligible.tolist()
    if c==0:
        # Two adjacent ribbons can both be visible in a long sampling window.
        # Do not use the carryover at either edge as this note's first flash.
        near = [k for k in candidates if max(-.279,span[0]*.51)<times[k]-r['q']<min(.483,span[1]*.60)]
        central = [k for k in near if -.105<times[k]-r['q']<.325]
        if len({times[k] for k in central})>=2 and len({times[k] for k in near})>=3 and (not candidates or candidates[0]>0 or
                any(q not in candidates for q in range(0,central[0]))):
            candidates = near
    run = _best_run(candidates, times, max_gap=.107 if c==0 else .087)
    brief = (c==0 and len(run)==2 and min(probs[run,c])>=.985 and
             times[run[-1]]-times[run[0]]>=max(.028,.79/fps))
    if not brief and (len(run) < 3 or times[run[-1]] - times[run[0]] < max(.063 if c == 0 else .076, 1.5/fps)):
        return reject('滑尾判定条持续时间不足')
    other = {times[k] for k in candidates} - {times[k] for k in run}
    if len(other) > 1 or run[0] == 0:
        return reject('滑尾判定条无法确认起点')
    onset = times[run[0]]
    dt = onset - r['q']
    if not max(-.435, .55*span[0]) < dt < min(.682, .55*span[1]):
        return reject('判定条偏离滑尾时刻')
    if r['kind'] == 'BREAK' and c == 0:
        return reject('绝赞星尾的无损判定条需要独立到达或移动轨迹印证')
    best = max(run, key=lambda k: probs[k, c])
    grade = STRIP_CLASSES[c]
    vote = dict(noteId=r['i'], grade=grade, frame=best+1, score=round(float(probs[best, c]), 5),
                onset=onset, track=[k+1 for k in run], source='strip', slide_shape=r['slide']['shape'])
    if c:
        vote['slide_text'] = grade
    return vote, [], trace


def _times(q, offsets, window):
    start, end = window
    return [round(max(start, min(max(start, end-.035), q+t)), 6) for t in offsets]


def _store(j, r, times, outcome):
    i = r['i']
    v, hits, trace = outcome
    j['final'][i] = v
    j['signals'][i] = hits
    r['sample_times'] = times
    r['sequence_trace'] = trace


def _touch(r, outer):
    zone = r['label']
    radii = dict(A=.968, B=.609, C=.174, D=.98, E=.798) if outer else dict(A=.615, B=.247, C=-.221, D=.646, E=.434)
    distance = .454 * radii[zone[0]]
    a = math.radians(r['a'])
    return dict(r, u=.5 + distance*math.sin(a), v=.5 - distance*math.cos(a), scale=.205)


def _late_touch(j, r, net, reader, spans, response, trace, fps):
    """At a window boundary, confirm a cut-off MISS at the same TOUCH centre."""
    if (fps<18 or 'glyph' not in net.temporal or min(-spans[r['i']][0],spans[r['i']][1])<.42
            or trace.get('touch_conflict') or trace['votes'][4]<.97
            or trace['letter'][-1]!=4 or trace['confidence'][-1]<.90
            or response[0][-1,2]<.93 or response[2][-1,3]<.73
            or np.any(response[0][:,:2]>.35) or j['window'][1]-r['q']<.36):
        return
    # Decode at the same centre as the original letter. Two views of the
    # same frame, or several times rounded to one frame, are not a track.
    frames = _times(r['q'], [k/30 for k in range(6,19)], j['window'])
    x,y,angle = trace['center']
    crop = dict(r,u=x,v=y,a=angle,times=frames,scale=.205)
    images = reader.frames(j['m'], j['area'], [crop])
    clips = [images[r['i'],k] for k in range(13)]
    chars, = net.temporal['glyph'](_batch([_tensor(img.crop((20,27,160,97)), (112,56)) for img in clips]))
    shape = np.asarray([geometry(r,spans[r['i']])],dtype=np.float32)
    block = _batch([_tensor(img,(72,56)) for img in clips])
    _, letters, _ = net.temporal['sequence'](block[None],shape)
    t = np.asarray(frames)
    original = r['sample_times'][-1]
    same = (letters[0,:,4]>.84) & (chars[:,4]>.79)
    matches = (t>=original) & (t<=original+.125) & same
    if (np.unique(t[matches]).size<2 or not np.any(matches&(t==original)) or
            np.any((t>original)&(t<original+.064)&(letters[0,:,:4].max(1)>.85))):
        return
    return dict(times=frames, letter=letters[0].round(5).tolist(),
                glyph=chars.round(5).tolist(), confirmed=t[matches].tolist())


def _pad_evidence(stamps, tiles, glyph):
    """Look for a newly printed grade at the pad itself, between the radial crops.

    The second line is only a timing cue. It cannot supply the grade. Two
    crops of one frame are a consistency check, never two independent hits.
    """
    cv = slide_review._cv()
    if cv is None or len(tiles) < 3 or len(stamps) != len(tiles):
        return
    def measure(im):
        h,s,v = cv.split(cv.cvtColor(np.asarray(im), cv.COLOR_RGB2HSV))
        grade = (s > 65) & (v > 115)
        timing = (s > 105) & (v > 100)
        counts=[]
        for mask in (grade & (h>=145) & (h<=177), grade & (h>=48) & (h<=88)):
            # A small isolated sparkle or a single edge is not a word.
            blocks=mask[74:98,52:127].reshape(24,3,25).sum(axis=(0,2))
            counts.append(int(blocks.sum()) if (blocks>=20).sum()>=2 else 0)
        for mask in (timing & ((h<9)|(h>174)), timing & (h>=99) & (h<=125)):
            counts.append(int(mask[102:123,52:127].sum()))
        return counts
    evidence=np.asarray([measure(tile) for tile in tiles])
    pairs=[]
    for k in range(1,len(tiles)-1):
        a,b,c=stamps[k-1:k+2]
        if not (.005<b-a<=.086 and .015<c-b<=.086):
            continue
        if np.array_equal(tiles[k],tiles[k+1]):
            continue
        current=evidence[k:k+2]
        for g in range(2):
            if (evidence[k-1,g]>=72 or current[:,g].min()<150 or
                    current[:,1-g].max()>=80 or current[:,g].max()<245):
                continue
            timing=int(current[0,2:].argmax())
            if (current[:,2+timing].min()<100 or current[:,3-timing].max()>=85
                    or evidence[k-1,2+timing]>=95):
                continue
            pairs.append((k,g,timing))
    if len(pairs)!=1:
        return
    k,g,timing=pairs[0]
    crops=((20,45,160,115),(27,53,153,115))
    block=_batch([_tensor(im.crop(box),(112,56)) for im in tiles[k-1:k+2] for box in crops])
    output,=glyph(block)
    prob=output[:,g+2].reshape(3,2)
    if not (np.all(np.isfinite(prob)) and prob[0].max()<.35 and
            prob[1:].min()>=.86 and prob[1:].max()>=.96):
        return
    return k,detector.CLASSES[g+2],('LATE','FAST')[timing],round(float(prob[1:].min()),5)


def _pad_word(j, row, net, reader, span, trace, fps):
    if (fps<18 or 'glyph' not in net.temporal or row['kind']!='TOUCH'
            or row.get('slide') or not row.get('label') or row['label'][0] not in 'ABCDE'
            or min(-span[0],span[1])<.43 or trace.get('touch_conflict')
            or j.get('judge_display')=='fast_late' or row.get('rivals')
            or len(row.get('sample_times',()))!=13 or row.get('scale')!=.23):
        return
    # A grade starting on the final sample may use one following frame
    # for confirmation only. Never start a grade on that extra frame.
    confirm=True
    for other in j['rows']:
        if (other['i']!=row['i'] and other['kind']=='TOUCH' and abs(other['q']-row['q'])<.45
                and math.hypot(other['u']-row['u'],other['v']-row['v'])<.19):
            if abs(other['q']-row['q'])<.32:
                return
            confirm=False
    times=list(row['sample_times'][6:])
    if len(set(times))<4 or times[-1]-row['q']>.33:
        return
    request=times.copy()
    next_frame=round(times[-1]+max(1/60,1/fps),6)
    if confirm and next_frame<=min(row['q']+.365,j['window'][1]-.035):
        request.append(next_frame)
    ask=dict(row,times=request)
    tiles=reader.frames(j['m'],j['area'],[ask])
    if len(ask['times'])<len(times) or any(abs(a-b)>.001 for a,b in zip(times,ask['times'])):
        return
    if len(ask['times'])==len(times)+1:
        stamp=ask['times'][-1]
        if (.015<stamp-times[-1]<=.060 and stamp<j['window'][1]
                and stamp<=row['q']+.365 and abs(stamp-next_frame)<=.020):
            times.append(stamp)
    hit=_pad_evidence(times,[tiles[row['i'],k] for k in range(len(times))],net.temporal['glyph'])
    if not hit:
        return
    k,grade,direction,score=hit
    if any(name!=detector.CLASSES.index(grade) and name<5 and p>.72
           for name,p in zip(trace.get('letter',()),trace.get('confidence',()))):
        return
    return dict(noteId=row['i'],grade=grade,frame=k+7,onset=times[k],evidence_time=times[k+1],
                track=[k+7,k+8],source='pad_word',direction=direction,score=score,touch=True)


def _edge_touch(j, row, net, reader, span, trace, fps, predict):
    """Follow a TOUCH word cut off by the right edge of the 13-frame clip."""
    if (fps<18 or 'glyph' not in net.temporal or min(-span[0],span[1])<.42 or
            trace.get('touch_conflict') or j['window'][1]-row['q']<.39):
        return
    score=trace['votes']
    c=int(np.argmax(score))
    if (c not in (2,3,4) or score[c]<.56 or trace['letter'][-1]!=c or
            trace['confidence'][-1]<.82 or max(trace['support'][-3:])<.58):
        return
    original=row.get('sample_times')
    n = [p for p in range(9,13) if trace['letter'][p]==c and
         trace['confidence'][p]>.79 and trace['support'][p]>.41]
    if not n or not original or original[n[0]]-row['q']<.147:
        return
    if c!=4 and len({original[k] for k in n})<2:
        return
    if c==4 and score[c]<.86:
        return
    stamps=_times(row['q'],[k/30 for k in range(3,16)],j['window'])
    x,y,angle=trace['center']
    ask=dict(row,u=x,v=y,a=angle,times=stamps,scale=.205)
    images=reader.frames(j['m'],j['area'],[ask])
    clips=[images[row['i'],k] for k in range(13)]
    chars,=net.temporal['glyph'](_batch([_tensor(im.crop((20,27,160,97)),(112,56)) for im in clips]))
    t=np.asarray(stamps)
    anchor=original[n[0]]
    grade=detector.CLASSES[c]
    zone=(t>=anchor-.005)&(t<=anchor+.17)
    strong=zone&(chars[:,c]>.73)
    if (len(np.unique(t[strong]))<2 or np.max(chars[strong,c])<.90 or
            np.any(zone&(np.delete(chars[:,:5],c,axis=1).max(1)>.79))):
        return
    hits=[]
    covered=set()
    for k in np.flatnonzero(zone):
        if stamps[k] in covered:
            continue
        covered.add(stamps[k])
        observed=predict(net,clips[k])
        boxes=[b for b in observed if b['score']>.66 and _complete(b)]
        if (len(boxes)>1 or any(v['grade']!=grade for v in boxes)
                or any(b.get('ambiguous') and b['score']>.62 for b in observed)):
            return
        if boxes and boxes[0]['score']>.76:
            hits.append(dict(boxes[0],frame=int(k)+1))
    if not hits or abs(stamps[hits[0]['frame']-1]-anchor)>.003:
        return
    if (len(hits)<2 or detector.overlap(hits[0]['box'],hits[1]['box'])<.55 or
            stamps[hits[1]['frame']-1]-anchor>.072):
        return
    best=max(hits,key=lambda h:h['score'])
    if best['score']<.829:
        return
    frames=[h['frame'] for h in hits]
    vote=dict(noteId=row['i'],grade=grade,frame=best['frame'],onset=anchor,track=frames,
              source='sequence',touch=True,box=best['box'],box_score=best['score'],
              score=round(float(min(best['score'],chars[strong,c].max())),5))
    data=dict(primary_times=original,primary=trace['letter'],primary_score=score,
              glyph=chars.round(5).tolist())
    out=dict(votes=score,letter=chars.argmax(1).tolist(),confidence=chars.max(1).round(4).tolist(),
             center=trace['center'],extended_touch=data)
    return stamps,(vote,hits,out)


def _observe_native(j, batch, images, net, reader, spans, fps, predict):
    """Retain a few native letter crops when a brief contact can be missed."""
    if fps < 18 or not {'contact', 'glyph', 'timing'} <= set(net.temporal):
        return
    from timeline_frames import panel
    # Use distinct timestamps from the decoder. Views of one frame are
    # corroboration of its type, never extra frames in a track.
    wanted = []
    high_rate = fps >= 48
    for row in batch:
        i = row['i']
        if row['label'] not in tuple('12345678') or row['kind'] not in ('TAP', 'BREAK', 'HOLD'):
            continue
        if j['final'][i]['grade'] != 'UNCERTAIN':
            if (not high_rate or not row.get('nearby') or
                    min(-spans[i][0], spans[i][1]) > .201):
                continue
            if not any(j['final'].get(v['noteId'],{}).get('grade','UNCERTAIN')=='UNCERTAIN'
                       for v in row['nearby']):
                continue
        # Hidden-letter displays still show MISS. Ignore other bare effects.
        if not high_rate and not any(v < 5 for v in row['sequence_trace']['letter']):
            continue
        wanted.append(row)
    if not wanted:
        return
    if high_rate:
        extra = [dict(r, times=_times(r['q'], [k/60 for k in range(-8, 20)], j['window']))
                 for r in wanted]
        images = reader.frames(j['m'], j['area'], extra)
        panels = reader.frames(j['m'], j['area'], extra, tile_fn=panel)
        stamps = {r['i']: r['times'] for r in extra}
    for row in wanted:
        i = row['i']
        t = stamps[i] if high_rate else row['sample_times']
        # Preserve the index of each unique source frame in the parent track.
        ids = [k for k, x in enumerate(t) if not k or x > t[k-1] + .0001]
        if len(ids) < 6:
            continue
        crops = [images[i,k] for k in ids]
        offsets = (-8, -4, 0, 4)
        inputs = _batch([_tensor(img.crop((20,27+y,160,97+y)), (112,56))
                         for img in crops for y in offsets])
        chars, = net.temporal['glyph'](inputs)
        chars = chars.reshape(len(ids),len(offsets),6)
        if high_rate:
            patch = _batch([_tensor(panels[i,k],(64,96))[:,:64] for k in ids])
            timing, = net.temporal['timing'](patch)
        else:
            timing = None
        # Recheck actual boxes only for plausible runs. A weak classifier
        # output by itself must never create a grade.
        word = np.sort(chars[:,:,:5],axis=1)[:,-2]
        eligible = word.max(1) >= .75
        if not np.any(eligible):
            continue
        if high_rate:
            check = eligible | (np.max(chars[:,:,:5],axis=(1,2)) > .84)
        else:
            check = eligible & (np.asarray(t)[ids] <= row['q']+.313)
        seen = {}
        for h in j['signals'][i]:
            if h.get('frame'):
                seen.setdefault(row['sample_times'][h['frame']-1], []).append(h)
        boxes = []
        for n,k in enumerate(ids):
            hits = seen.get(t[k])
            if hits is None and check[n]:
                hits = predict(net, crops[n])
            boxes.append(hits or [])
        row['_native'] = ([t[k] for k in ids], ids, chars, timing, boxes)


def _key_miss_boxes(net, image, predict):
    """Recover neutral lettering against a saturated lane. One frame, one box."""
    raw = predict(net,image)
    if raw and (len(raw)!=1 or raw[0]['grade']!='MISS' or not _complete(raw[0])
                or raw[0]['score']>=.80):
        return raw
    # Luminance and the neutral component both preserve grey strokes, but
    # suppress different coloured effects. They are not independent times.
    neutral = Image.fromarray(np.asarray(image).min(axis=2))
    boxes = []
    for plane in (image.convert('L'),neutral):
        hits = predict(net,plane.convert('RGB'))
        if (len(hits)!=1 or hits[0]['grade']!='MISS' or not _complete(hits[0])
                or hits[0]['score']<.80):
            return raw
        boxes.append(hits[0])
    a,b = boxes
    if (max(a['score'],b['score'])<.85 or detector.overlap(a['box'],b['box'])<.75
            or (raw and detector.overlap(raw[0]['box'],a['box'])<.50)):
        return raw
    return [dict(a,score=min(a['score'],b['score']),grey_views=True)]


def _probe_key_miss(j, row, span, images, net, predict, fps):
    """Check the *end* of the original clip before a lamp can settle a jack."""
    i = row['i']
    if (j.get('mode_name')!='test' or fps<15 or row['kind']!='TAP' or
            row['label'] not in tuple('12345678') or row.get('rivals') or
            j['final'][i]['grade'] not in ('UNCERTAIN','NORMAL','PERFECT','CRITICAL_PERFECT')):
        return
    s, t = row['sequence_trace'], row['sample_times']
    word, conf = s['letter'], s['confidence']
    late = [k for k,x in enumerate(t) if .145 <= x-row['q'] <= min(.325,span[1]-.086)]
    grey = _best_run([k for k in late if word[k]==4 and conf[k]>=.90],t)
    # A single word already visible on entry, fading out with no second
    # membership peak. Ownership is checked across batch boundaries below.
    end = next((k for k,c in enumerate(word) if c!=word[0]),len(word))
    fading = (-.215 <= span[0] <= -.069 and word[0] in (0,1) and
              end>=3 and min(conf[:3])>=.90 and t[end-1]-row['q']<=.095 and
              max(s['support'])<.80 and all(c in (4,5) for c in word[end:]))
    if not fading and len(grey)<2:
        return
    hits = [dict(h,frame=k+1) for k in late for h in _key_miss_boxes(net,images[i,k],predict)]
    row['_late_key'] = fading, len(grey)>=2, hits


def guard_key_words(j, fps):
    """Resolve conflicts after all base refinements, before R8 and the AI queue."""
    last = {}
    for row in j['rows']:
        if 'slide' in row:
            continue
        prev = last.get(row['label'])
        last[row['label']] = row
        probe = row.pop('_late_key',None)
        if not probe:
            continue
        i, s, t = row['i'], row['sequence_trace'], row['sample_times']
        v = j['final'][i]
        if v['grade'] not in ('UNCERTAIN','NORMAL','CRITICAL_PERFECT','PERFECT'):
            continue
        fading, grey, hits = probe
        inherited = False
        if fading and prev and prev['kind']=='TAP' and .069<=row['q']-prev['q']<=.215:
            prior = j['final'][prev['i']]
            if (prior['grade']==detector.CLASSES[s['letter'][0]] and
                    prior.get('source')=='sequence' and prior.get('box_score',0)>=.80):
                occupied = {prev['sample_times'][k-1] for k in prior['track']}
                inherited = len(occupied.intersection(_runs(row,s['letter'][0])))>=2
        anchors = [h for h in hits if h['grade']=='MISS' and _complete(h) and h['score']>=.80]
        stamps = [t[h['frame']-1] for h in anchors]
        consistent = (len(anchors)>=2 and len(anchors)==len(hits) and
                      stamps[-1]-stamps[0]>=max(.05,1/fps)-1e-6 and
                      all(.0001<b-a<=.071 for a,b in zip(stamps,stamps[1:])) and
                      all(detector.overlap(anchors[0]['box'],h['box'])>=.50 for h in anchors))
        stale = (inherited and v['grade'] in ('NORMAL','UNCERTAIN') and
                 v.get('source') in (None,'feedback') and not s.get('contact_frame'))
        if not stale and not (grey and consistent):
            continue
        s['late_key_boxes'] = hits
        if (stale and consistent and not s.get('flat_before_key') and
                stamps[0]-prev['q']>=.258 and not j['signals'][i]):
            best = max(anchors,key=lambda h:h['score'])
            j['signals'][i] = hits
            j['final'][i] = dict(noteId=i,grade='MISS',source='delayed',late_miss=True,
                                 frame=best['frame'],box=best['box'],score=best['score'],
                                 onset=stamps[0],track=[h['frame'] for h in anchors])
        else:
            s['key_word_conflict'] = True
            j['final'][i] = _uncertain(row,'同键黄光缺少独立判定，需核对延迟字样' if stale else
                                       '连续帧判定与后续 MISS 文字框冲突')


def _read_notes(j, batch, net, mr, spans, fps, predict, delayed):
    # Prepare the two possible positions for touch lettering. Different grades
    # from the two crops are a conflict, never two observations of one hit.
    expanded = []
    for r in batch:
        row = dict(r, times=_times(r['q'], [k/30 for k in range(-3, 10)], j['window']))
        if r['label'] and r['label'][0] in 'ABCDE':
            expanded.extend((_touch(row, False), dict(_touch(row, True), i=-r['i'])))
        else:
            expanded.append(row)
    images = mr.frames(j['m'], j['area'], expanded)
    if 'impact' in net.temporal:
        for r in batch:
            if r['label'] in tuple('12345678'):
                i = r['i']
                r['_letter_chips'] = np.stack([_tensor(images[i,k], (80,64)) for k in range(13)])
                r['_characters'] = _batch([_tensor(images[i,k].crop((20,27,160,97)), (112,56))
                                            for k in range(13)])
    proposals = {}
    for pos in range(0, len(expanded), 20):
        chunk = expanded[pos:pos+20]
        clips = [_batch([_tensor(images[r['i'], k], (72, 56)) for k in range(13)]) for r in chunk]
        info = [geometry(r, spans[abs(r['i'])]) for r in chunk]
        score, frames, support = net.temporal['sequence'](np.stack(clips), np.asarray(info, dtype=np.float32))
        for idx, row in enumerate(chunk):
            idx0 = row['i']
            def find(k):
                return predict(net, images[idx0, k])
            i = abs(idx0)
            out = read_sequence(dict(row, i=i), spans[i], row['times'], score[idx], frames[idx], support[idx, :, 1], find, fps)
            if (out[0]['grade']=='UNCERTAIN' and int(score[idx].argmax())==3 and not row['label'][:1] in 'ABCDE'):
                linked = _linked_candidate(row,row['times'],frames[idx],support[idx,:,1],find,spans[i],out[1])
                if linked:
                    out[2]['before_good'] = linked
            if out[0]['grade']=='UNCERTAIN' and row['label'][:1] in 'ABCDE' and fps>=15:
                touch = _touch_track(row,spans[i],out[2],find)
                if touch:
                    out = touch
            # On a nearly uniform crop, grey text or a timing-only label can
            # resemble MISS even to several independent classifiers. The
            # first three slices precede the hit. Ignore rotated black corners.
            if (row['label'] in tuple('12345678') and
                    np.ptp(clips[idx][:3, :, 12:44, 12:60], axis=(0, 2, 3)).max() <= 6 / 255.):
                out[2]['flat_before_key'] = True
            out[2]['center'] = [row['u'], row['v'], row['a']]
            if i in proposals:
                prev = proposals[i][1][0]
                if prev['grade'] != 'UNCERTAIN':
                    if out[0]['grade'] not in ('UNCERTAIN', prev['grade']):
                        out[2]['touch_conflict'] = True
                        out = (_uncertain(row | {'i': i}, '两种触摸判定位置存在冲突'), [], out[2])
                    elif prev['score'] >= out[0].get('score', 0):
                        continue
                elif out[0]['grade']=='UNCERTAIN':
                    other = proposals[i][1][2]['votes']
                    if max(other[:5])>=max(out[2]['votes'][:5]):
                        continue
            proposals[i] = (row['times'], out)
    unresolved = []
    for r in batch:
        times, result = proposals[r['i']]
        _store(j, r, times, result)
        if ('bloom' in net.temporal and r['kind'] == 'TOUCH' and r['label'][:1] in 'ABCDE'
                and result[0]['grade'] == 'UNCERTAIN' and not result[2].get('touch_conflict')):
            i = r['i']
            edge = _edge_touch(j,r,net,mr,spans[i],result[2],fps,predict)
            if edge:
                _store(j,r,*edge)
                continue
            if '_r16' in j:
                j['_r16'].inspect('pad',j,r,mr)
            pad=_pad_word(j,r,net,mr,spans[i],result[2],fps)
            if pad:
                result[2]['_pad_word']=pad
            pair = _batch([[_tensor(images[z,k], (80,64)) for z in (i,-i)] for k in range(13)])
            result[2]['_bloom'] = tuple(y[0] for y in net.temporal['bloom'](pair[None]))
            result[2]['_outer_touch'] = np.rint(pair[:,1].transpose(0,2,3,1)*255).astype(np.uint8)
            late = _late_touch(j, r, net, mr, spans, result[2]['_bloom'], result[2], fps)
            if late:
                result[2]['late_touch'] = late
        if (result[0]['grade'] == 'UNCERTAIN' and not r.get('nearby') and
                not r.get('rivals') and r['kind'] != 'TOUCH' and j['window'][1]-r['q'] >= .24 and
                result[2]['votes'][4] > .10):
            unresolved.append(r)
        _probe_key_miss(j,r,spans[r['i']],images,net,predict,fps)
    _observe_native(j, batch, images, net, mr, spans, fps, predict)
    if j.get('scene')=='dual' or j.get('dual_second_pass'):
        import dual_review
        dual_review.read_hidden_words(j,batch,images,net,spans,fps,predict)
    if not unresolved:
        return
    times, late = mr.late_frames(j['m'], j['area'], unresolved, j['window'])
    for r in unresolved:
        i = r['i']
        if j['final'][i].get('source')=='word_track':
            continue
        stamps = times.get(i, [])
        hits = [dict(hit, frame=k+4) for k,x in enumerate(stamps)
                if x-r['q']<=spans[i][1]-.086 for hit in predict(net, late[i, k])]
        v = delayed(dict(r, late_times=stamps), hits, fps)
        if v and all(h['grade'] == 'MISS' for h in j['signals'][i]):
            # delayed_miss already excluded clipped boxes from the onset.
            v['source'] = 'delayed'
            j['final'][i] = v
            j['signals'][i] = hits
            r['sample_times'] = r['times'] + stamps
            r['sequence_trace']['late_resample'] = True


def _arrival_vote(r, times, span, trace, predictions, hidden, fps):
    """Require a new, oriented strip or the observed end of a silent trail."""
    if fps < 18 or r['slide'].get('stack_ids') or len(set(times)) < 23:
        return
    hit, phase, glyph = predictions
    # Suppress lingering ribbons, camera cuts and truncated tracks at clip edges.
    peak = hit[:, :4].max(axis=0)
    c = int(peak.argmax())
    if peak[c] < .968 or np.delete(peak, c).max() > .39:
        return
    active = np.flatnonzero(hit[:, c] > .81).tolist()
    run = _best_run(active, times, .059)
    if (len(run) < 2 or len(run) > 6 or run[0] < 2 or run[-1] >= len(times)-1 or
            {times[k] for k in run} != {times[k] for k in active}):
        return
    k = run[0]
    if (phase[max(0,k-5):k, 0].max() < .72 or phase[run,1].max() < .80 or
            phase[k+1:k+8, 2].max() < .76):
        return
    dt = times[k] - r['q']
    if not max(-.425, span[0]*.57) < dt < min(.684, span[1]*.57):
        return
    no_overlap = min(-span[0], span[1]) > .90
    area = np.abs(np.asarray(times) - times[k]) <= .175
    classes = np.asarray(trace['letter'])
    prob = np.asarray(trace['confidence'])
    if c == 3:
        # The display can hide successful ribbons. Only an independently
        # detected disappearance counts. A blank strip alone is inconclusive.
        if (not hidden or not no_overlap or r['kind']=='BREAK' or abs(dt) > .158 or
                glyph[:, :3].max() > .37 or np.any((classes < 3) & (prob > .84))):
            return
        grade = 'NORMAL'
        track = run
        best = k
    else:
        if c == 0 and (hidden or r['kind']=='BREAK' or not -.21 < dt < .33):
            return
        if min(-span[0],span[1]) < .37:
            return
        if np.any(area & (classes != 3) & (classes != c) & (prob > .89)):
            return
        if glyph[area,c].max() < .9:
            return
        supported = area & (classes == c) & (prob > .905) & (glyph[:,c] > .65)
        track = _best_run(np.flatnonzero(supported), times, .107)
        if not track or (len(track)<2 and (max(prob[track]) < .959 or peak[c] < .991)):
            return
        if min(abs(times[z]-times[k]) for z in track) > .107:
            return
        best = max(track, key=lambda z: prob[z]*glyph[z,c])
        grade = STRIP_CLASSES[c]
    out = dict(noteId=r['i'], grade=grade, source='arrival', onset=times[k],
               score=round(float(peak[c]),5), track=[int(z)+1 for z in track],
               frame=int(best)+1, slide_shape=r['slide']['shape'])
    if c in (1,2):
        out['slide_text'] = grade
    return out


def _apply_bloom(j, spans, fps):
    if 'bloom' not in (j.get('temporal_models') or {}):
        return
    from motion_review import observed_touch, touch_transition, touch_loss
    hidden = j.get('sampling', {}).get('hidden_letters', False)
    for row in j['rows']:
        trace = row.get('sequence_trace') or {}
        response = trace.pop('_bloom', None)
        outer = trace.pop('_outer_touch',None)
        pad = trace.pop('_pad_word',None)
        i = row['i']
        if response is None or j['final'][i]['grade'] != 'UNCERTAIN':
            continue
        hits = j['signals'][i]
        if any(h.get('ambiguous') or (h['grade'] not in ('CRITICAL_PERFECT', 'PERFECT')
                                     and h['score'] >= .66) for h in hits):
            continue
        args = (row, row['sample_times'], spans[i], trace, response, hidden, fps)
        vote = observed_touch(*args)
        if vote is None:
            vote = touch_loss(*args) or touch_transition(*args)
        if vote is None and hidden:
            from motion_review import golden_flower
            vote = golden_flower(row,spans[i],trace,response,outer,fps)
        if vote is None:
            from motion_review import expanding_touch
            vote = expanding_touch(row,spans[i],trace,response,outer,hidden,fps)
        if vote is None:
            vote = touch_word(*args)
        if pad and not hidden:
            if vote and (vote['grade']!=pad['grade'] or
                         (vote.get('direction') in ('FAST','LATE') and vote['direction']!=pad['direction'])):
                trace['touch_conflict']=True
                continue
            vote=pad
            trace['pad_check']=dict(frames=pad['track'],verified=True)
            if pad['track'][-1]==len(row['sample_times'])+1:
                # Preserve the original 13 model inputs. Register the actual
                # confirmation time only after conflict checks accepted it.
                row['sample_times']=[*row['sample_times'],pad['evidence_time']]
                trace['pad_check']['confirmation_time']=pad['evidence_time']
        if vote:
            j['final'][i] = vote
            trace['touch_effect'] = dict(signal=np.round(response[0], 4).tolist(),
                                          phase=np.round(response[1], 4).tolist(),
                                          still=np.round(response[2], 4).tolist())


def _first_strip(row, vote, times, span, trace, signals):
    """Look back for a new ribbon before the longest legible run."""
    if vote.get('source') != 'strip' or vote['grade'] != 'CRITICAL_PERFECT':
        return
    if min(-span[0], span[1]) < .40:
        return
    hit, phase, glyph = signals
    t = np.asarray(times)
    old = vote['onset']
    dt = t - row['q']
    early = ((t < old-.026) & (t >= old-.209) &
             (dt > max(-.22, .51*span[0])) & (dt < min(.318, .51*span[1])))
    raw = np.asarray(trace['letter'])
    cf = np.asarray(trace['confidence'])
    reading = (raw == 0) & (cf > .89) & (glyph[:,0] > .72)
    strong = ((hit[:,0] > .91) & (phase[:,1] > .74)) | (
        reading & (t < old-.071) & (hit[:,0] > .77) & (phase[:,1] > .38))
    candidates = np.flatnonzero(early & strong)
    if not len(candidates):
        return
    k = int(candidates[0])
    neighborhood = (t >= t[k]-.036) & (t <= old+.035)
    if (k < 2 or k+2 >= len(times) or t[k]-t[k-1] < .015 or
            (hit[k+1,0] < .78 and not reading[k]) or phase[k-2:k,0].max() < .56 or
            phase[k+1:k+6,2].max() < .56 or
            np.any(neighborhood & (raw > 0) & (raw < 3) & (cf > .72)) or
            np.any(hit[neighborhood,1:4] > .49)):
        return
    shown = (raw == 0) & (cf > .86) & (glyph[:,0] > .54)
    fragment = (old - t[k] > .053 and hit[k+1,0] > .82 and
                phase[k+1,1] > .48 and (glyph[k,0] > .24 or np.any(shown[k:k+4])) and
                (old - t[k] > .084 or glyph[k,0] > .24) and hit[k,0] > .94 and
                phase[k,1] > .84)
    if not (shown[k] or fragment):
        return
    vote['onset'] = times[k]
    if shown[k] and k+1 not in vote['track']:
        vote['track'] = [k+1] + vote['track']
    return k


def supplemental_ribbon(row, times, span, trace, response, hidden, fps, lookup):
    """Follow a single new oriented strip in a window with several ribbons."""
    if (fps<18 or row['slide'].get('stack_ids') or len(times)!=39 or
            len(set(times))<22 or min(-span[0],span[1])<.245):
        return
    from motion_review import _n
    hit,phase,chip = response
    t=np.asarray(times)
    raw=np.asarray(trace['letter'])
    prob=np.asarray(trace['confidence'])
    peak=hit[:,:4].max(0)
    c=int(peak.argmax())
    if peak[c]<.952:
        return
    if c in (0,3) and row['kind']=='BREAK':
        return
    entering=(hit[:,c]>.80)&(phase[:,1]>.54)
    if not np.any(entering):
        return
    k=int(np.flatnonzero(entering)[0])
    rel=t-t[k]
    dt=t[k]-row['q']
    near=(rel>=-.015)&(rel<.129)
    before=(rel<-.01)&(rel>-.17)
    after=(rel>.01)&(rel<.209)
    cue=near&(hit[:,c]>.79)
    if (not np.any(before&(phase[:,0]>.67)) or not np.any(after&(phase[:,2]>.63))
            or not np.any(near&(phase[:,1]>.82)) or _n(t,cue)<2
            or not np.any(near&(hit[:,c]>.944)) or
            np.any((np.abs(rel)>.148)&entering&(hit[:,c]>.89)) or
            np.any(np.delete(hit[near,:4],c,axis=1)>.39)):
        return
    visible=(raw<3)&(prob>.8)
    if c==0 or (c==3 and not hidden):
        if (hidden or not max(-.264,.55*span[0])<dt<min(.357,.57*span[1]) or
                np.any((raw>0)&visible&(rel>-.052)&(rel<.178))):
            return
        # The centre of the strip and its recognisable fragment can emerge
        # at different times when a hand moves across the screen.
        window=(rel>=-.007)&(rel<=.164)
        letters=window & (raw==0) & (prob>.83)
        glyph=window & (chip[:,0]>.80)
        if c==3:
            if (_n(t,letters)<2 or not np.any(letters&cue) or peak[c]<.981):
                return
        elif not ((_n(t,letters)>=2 and np.any(letters&glyph)) or
                  (np.any(letters) and _n(t,glyph)>=2 and np.any(glyph&cue))):
            return
        support=letters|glyph
        if not np.any(support&(rel<.115)):
            return
        grade='NORMAL'
    elif c==3:
        # Hidden ribbons are accepted only when the model locates an
        # isolated change of the trail, including both approach and fade.
        if (not hidden or min(-span[0],span[1])<.514 or not -.155<dt<.134 or
                np.any(visible) or chip[:,:3].max()>.36 or peak[c]<.991 or
                _n(t,cue)<3 or _n(t,before&(phase[:,0]>.8))<2 or
                _n(t,after&(phase[:,2]>.8))<2 or not np.any(cue&(phase[:,1]>.93))):
            return
        grade='NORMAL'
        support=cue
    else:
        window=(rel>=-.004)&(rel<.154)
        glyph=window & (chip[:,c]>.87)
        fresh=window & (raw==c) & (prob>.91)
        if (not -.43<dt<.665 or _n(t,glyph)<2 or peak[c]<.989 or
                not np.any(glyph&cue) or not np.any(glyph&(rel<.057))):
            return
        # A very late green ribbon can appear directly across a subsequent
        # route's endpoint. Require the other route to have a separate
        # confirmed arrival and a distinct tangent before assigning either.
        if not max(-.27,.55*span[0])<dt<min(.43,.58*span[1]):
            other=lookup.get((row['i'],1 if dt>0 else -1))
            if not other or not other[0]:
                return
            if dt>0:
                if (not hidden or c!=2 or dt<.45 or _n(t,glyph)<3 or
                        abs(t[k]-other[1])>.25 or other[2]!='NORMAL'):
                    return
            elif not (c==1 and np.any(fresh) and t[k]-other[1]>.073 and
                      other[2] in ('NORMAL','CRITICAL_PERFECT')):
                return
        elif not np.any(fresh):
            return
        support=glyph
        grade=STRIP_CLASSES[c]
    ids=np.flatnonzero(support)
    anchor=int(ids[0])
    if rel[anchor]>.124:
        return
    vote=dict(noteId=row['i'],source='arrival',grade=grade,frame=anchor+1,
              onset=times[k],score=round(float(peak[c]),5),
              track=[int(z)+1 for z in ids],slide_shape=row['slide']['shape'])
    if c in (1,2):
        vote['slide_text']=grade
    return vote


def _adjacent_ribbons(rows, final):
    lanes = {}
    for r in rows:
        if r.get('slide') and not r['slide'].get('stack_ids'):
            lanes.setdefault(r['label'], []).append(r)
    lookup = {}
    for lane in lanes.values():
        lane.sort(key=lambda x:x['q'])
        for pos,r in enumerate(lane):
            bearing = direction(r['slide'])
            if bearing is None:
                continue
            for step in (-1,1):
                if not 0 <= pos+step < len(lane):
                    continue
                other = lane[pos+step]
                angle = direction(other['slide'])
                v = final[other['i']]
                if (angle is None or 'onset' not in v or v['grade']=='UNCERTAIN' or
                        abs(other['q']-r['q'])<.22 or abs(other['q']-r['q'])>1.05):
                    continue
                if angle in (-1,0,1) or bearing in (-1,0,1):
                    separate = bearing != angle
                else:
                    separate = abs(bearing-angle)>=18
                lookup[r['i'],step] = (separate, v['onset'], v['grade'])
    return lookup


def _apply_arrival(j, spans, fps):
    hidden = j.get('sampling', {}).get('hidden_letters', False)
    missing = []
    def accept(row, trace, signals, vote):
        j['final'][row['i']] = vote
        trace['arrival'] = dict(signal=np.round(signals[0], 4).tolist(),
                                phase=np.round(signals[1], 4).tolist(),
                                letters=np.round(signals[2], 4).tolist())
    for r in j['rows']:
        trace = r.get('sequence_trace') or {}
        signals = trace.pop('_arrival', None)
        if signals is None:
            continue
        current = j['final'][r['i']]
        if current['grade'] != 'UNCERTAIN':
            if not hidden:
                first = _first_strip(r, current, r['sample_times'], spans[r['i']], trace, signals)
                if first is not None:
                    trace['arrival_frame'] = first+1
            continue
        vote = _arrival_vote(r, r['sample_times'], spans[r['i']], trace, signals, hidden, fps)
        if vote:
            accept(r, trace, signals, vote)
        else:
            missing.append((r, trace, signals))
    # Resolve independent observations first. Only those decisions may
    # disambiguate a delayed loss on another route sharing the same key.
    for second_pass in (False, True):
        if not missing:
            break
        lookup = _adjacent_ribbons(j['rows'],j['final']) if second_pass else {}
        remaining = []
        for r,trace,signals in missing:
            vote = supplemental_ribbon(r, r['sample_times'], spans[r['i']], trace,
                                       signals, hidden, fps, lookup)
            if not vote and not second_pass:
                vote = break_ribbon(r, r['sample_times'], spans[r['i']], trace, signals, hidden, fps)
                if not vote:
                    vote = short_strip(r,r['sample_times'],spans[r['i']],trace,signals,hidden,fps)
                if not vote:
                    vote = trail_end(r,r['sample_times'],spans[r['i']],trace,signals,hidden,fps)
                if not vote:
                    vote = aligned_ribbon(r, r['sample_times'], spans[r['i']], trace, signals, hidden, fps)
                    if vote:
                        grade, onset, event, phase, letters = trace['_ribbon']
                        trace['ribbon'] = dict(grade=grade.round(4).tolist(),
                                               onset=onset.round(4).tolist(),
                                               event=event.round(4).tolist(),
                                               phase=phase.round(4).tolist(),
                                               letters=letters.round(4).tolist())
            if vote:
                accept(r, trace, signals, vote)
            elif np.max(signals[0][:,1:3])>.98:
                remaining.append((r,trace,signals))
        missing = remaining
    for r in j['rows']:
        (r.get('sequence_trace') or {}).pop('_ribbon', None)


@lru_cache(maxsize=128)
def _isolated_region(angle, other):
    """Pixels of one ribbon outside the other route, in units of ring radius."""
    u, v = np.meshgrid(np.linspace(-.07, .90, 108), np.linspace(-.215, .215, 48))
    def local_axis(a):
        # Relative to the end point, X tangential, Y radially inward.
        if a in (-1,1):
            return (.979-v*a)*np.sin(u*a), .99-(.979-v*a)*np.cos(u*a)
        phi = math.radians(a)
        return u*math.cos(phi) - v*math.sin(phi), u*math.sin(phi)+v*math.cos(phi)
    x, y = local_axis(angle)
    if other in (-1,1):
        along = np.arctan2(x,.99-y)*other
        side = np.hypot(x,.99-y)-.979
    else:
        phi = math.radians(other)
        along = x*math.cos(phi)+y*math.sin(phi)
        side = y*math.cos(phi)-x*math.sin(phi)
    return (along < -.045) | (along > .88) | (np.abs(side) > .141)

def _branch_vote(r, times, span, original, isolated, fps):
    """Only confirm a non-loss when both crops show a legible new strip."""
    if (fps < 18 or r['kind'] == 'BREAK' or
            r['slide'].get('shape') != 'normal' or min(-span[0],span[1]) < .40):
        return
    t = np.asarray(times)
    dt = t-r['q']
    zone = (dt > max(-.275,span[0]*.52)) & (dt < min(.43,span[1]*.54))
    if np.any(zone & (np.maximum(original[:,1:3],isolated[:,1:3]).max(1) > .71)):
        return
    valid = (original[:,0] >= STRIP_MIN) & zone
    track = _best_run(np.flatnonzero(valid), times, .103)
    separate = _best_run(np.flatnonzero(valid & (isolated[:,0] >= .935)),times,.103)
    if (len(track)<2 or len(separate)<2 or not set(separate).issubset(track) or
            times[separate[-1]]-times[separate[0]] < .027 or
            times[separate[0]]-times[track[0]] > .111):
        return
    old = t < times[track[0]]-.001
    if (len(set(t[old & (original[:,3]>.81)])) < 2 or
            np.any(old & (original[:,0]>.90)&(dt>-.30))):
        return
    best = max(separate,key=lambda k: min(original[k,0],isolated[k,0]))
    return dict(noteId=r['i'], grade='NORMAL', frame=int(best)+1,
                score=round(float(min(original[best,0],isolated[best,0])),5),
                onset=times[track[0]], track=[int(k)+1 for k in separate],
                source='branch_strip', slide_shape='normal', stacked=True)


def _read_branches(j, batch, net, reader, angles):
    if 'arrival' not in net.temporal or 'strip' not in net.temporal:
        return
    group = []
    for r in batch:
        ids = r['slide'].get('stack_ids', ())
        angle = direction(r['slide'])
        if (len(ids)!=2 or r['i'] not in ids or not angle or
                r['label'] not in tuple('12345678')):
            continue
        stamps = _times(r['q'], [k/30 for k in range(-15,24)], j['window'])
        group.append(dict(r, times=stamps, angle=angle))
    if not group:
        return
    images = reader.frames(j['m'],j['area'],group,tile_fn=strip)
    originals = {r['i']:r for r in batch}
    for r in group:
        i = r['i']
        data = _batch([_tensor(images[i,k], (108,48)) for k in range(39)])
        ids = r['slide']['stack_ids']
        angle = r['angle']
        other = angles.get(ids[int(i==ids[0])])
        if not other or other==angle:
            continue
        mask = _isolated_region(angle,other)
        if mask.mean() < .48:
            continue
        isolated = np.where(mask, data, np.float32(.063))
        whole, = net.temporal['strip'](data)
        single, = net.temporal['strip'](isolated)
        originals[i]['_branch'] = (r['times'],angle,whole,single)


def _apply_branches(j, spans, fps):
    # The two notes may be on different sampler batches. Pair by chart IDs,
    # never by row order or by a shared detector crop.
    lookup = {r['i']:r for r in j['rows'] if 'slide' in r}
    saved = {i:r.pop('_branch') for i,r in lookup.items() if '_branch' in r}
    if not saved or j.get('sampling',{}).get('hidden_letters'):
        return
    for i in saved:
        ids = lookup[i]['slide']['stack_ids']
        if len(ids)!=2 or i!=ids[0] or ids[1] not in saved:
            continue
        other = ids[1]
        a, b = lookup[i], lookup[other]
        if (set(b['slide']['stack_ids']) != {i,other} or
                a['label'] != b['label'] or abs(a['q']-b['q'])>1e-6 or
                saved[i][1] == saved[other][1]):
            continue
        span = (min(spans[i][0],spans[other][0]),max(spans[i][1],spans[other][1]))
        pair = []
        for k in ids:
            times, angle, whole, single = saved[k]
            v = _branch_vote(lookup[k],times,span,whole,single,fps)
            if not v:
                break
            trace = dict(angle=angle,letter=whole.argmax(1).tolist(),
                         confidence=whole.max(1).round(5).tolist(),
                         isolated=single[:,0].round(5).tolist())
            pair.append((k,times,(v,[],trace)))
        if len(pair)!=2:
            pair = _paired_strips((a,b),saved,span,fps) or []
        if len(pair)==2 and abs(pair[0][2][0]['onset']-pair[1][2][0]['onset'])<=.144:
            for k,times,outcome in pair:
                _store(j, lookup[k], times, outcome)


def _observe_early(j, batch, net, reader, spans, fps, routes):
    """Read a long slide from its actual head while the frame is still live."""
    if not routes or fps<18 or not {'strip','arrival'} <= set(net.temporal):
        return
    for head in batch:
        for row in routes.get(head['i'],()):
            angle = direction(row['slide'])
            span = spans[row['i']]
            start, end = head['q'], row['q']
            if (row['kind']!='SLIDE' or row['slide'].get('shape')!='normal'
                    or row['slide'].get('stack_ids') or angle is None
                    or row['label'] not in tuple('12345678') or span[1]<.43
                    or not .8<=end-start<=3.50 or (end-start+2.6)*fps>400):
                continue
            # Cap the look-ahead. Retain only small route-oriented strips.
            # The previous ribbon must have room to disappear independently.
            count = int(math.ceil((end-start+.10)*30))
            frames = _times(start,[k/30 for k in range(-3,count)],j['window'])
            copy = dict(row,angle=angle,times=frames)
            images = reader.frames(j['m'],j['area'],[copy],tile_fn=strip)
            pixels = _batch([_tensor(images[row['i'],k],(108,48)) for k in range(len(frames))])
            prob, = net.temporal['strip'](pixels)
            t = np.asarray(frames)
            marks = (prob[:,2]>.93)&(t>=start+.10)&(t<end-.32)&(t>end+span[0]+.41)
            if np.unique(t[marks]).size<4:
                continue
            first = int(np.flatnonzero(marks)[0])
            pos = max(0,min(len(frames)-39,first-14))
            if pos+39>len(frames):
                continue
            response = net.temporal['arrival'](pixels[None,pos:pos+39])
            row['_advance'] = (frames,prob,tuple(y[0] for y in response),pos,start,head['i'])


def _early_good(row, span, reading):
    """Both the early GOOD ribbon and its arrival must be visible in the lane."""
    times,prob,(hit,stage,glyph),pos,start,origin=reading
    t = np.asarray(times)
    head = row['slide'].get('head_id')
    end = row['q']
    if (origin!=head or row['kind']!='SLIDE' or row['slide'].get('stack_ids')
            or row['slide'].get('shape')!='normal' or not .8<=end-start<=3.50
            or span[1]<.43 or np.any(np.diff(t)<0)):
        return
    interval=(t>=start+.06)&(t<end-.29)&(t>end+span[0]+.34)
    marks=np.flatnonzero(interval&(prob[:,2]>.93))
    if len(np.unique(t[marks]))<4:
        return
    a,b=int(marks[0]),int(marks[-1])
    if (not start+.10<=t[a]<end-.45 or not .088<t[b]-t[a]<.338 or
            t[a]<end+span[0]+.41 or np.max(np.diff(t[marks]))>.084 or
            np.min(prob[a:b+1,2])<.67 or max(prob[marks,2])<.97):
        return
    before=(t<t[a]-.003)&(t>=t[a]-.139)
    after=(t>t[b]+.004)&(t<t[b]+.177)
    if (len(np.unique(t[before&(prob[:,3]>.81)]))<2 or
            not np.any(after&(prob[:,3]>.82)) or
            np.any(interval & (prob[:,:2].max(1)>.73))):
        return
    rel=t[pos:pos+39]-t[a]
    stamp=t[pos:pos+39]
    printed=(glyph[:,2]>.81)&(rel>=-.003)&(rel<.237)
    early=(hit[:,2]>.78)&(stage[:,1]>.36)&(abs(rel)<.102)
    if (len(np.unique(stamp[printed]))<3 or not np.any(early)
            or not np.any((rel>-.138)&(rel<.04)&(stage[:,0]>.46))
            or not np.any((rel>.053)&(rel<.324)&(stage[:,2]>.70))
            or np.any((abs(rel)<.18)&(glyph[:,:2].max(1)>.61))):
        return
    best=int(marks[np.argmax(prob[marks,2])])
    return dict(noteId=row['i'],grade='GOOD',direction='FAST',source='early_strip',
                slide_text='GOOD',slide_shape='normal',early_head=origin,
                frame=best+1,track=[int(k)+1 for k in marks],onset=times[a],
                score=round(float(prob[best,2]),5))


def _apply_early(j, spans):
    lanes = {}
    for r in j['rows']:
        if 'slide' in r:
            lanes.setdefault(r['label'],[]).append(r)
    for lane in lanes.values():
        for r in lane:
            reading = r.pop('_advance',None)
            i = r['i']
            if not reading or j['final'][i]['grade']!='UNCERTAIN':
                continue
            trace = r['sequence_trace']
            if any(code<3 and cf>.80 for code,cf in zip(trace['letter'],trace['confidence'])):
                continue
            vote = _early_good(r,spans[i],reading)
            if not vote:
                continue
            t = vote['onset']
            # Another tail on this key must not be able to claim this track.
            def clashes(x):
                if x is r:
                    return False
                approved = j['final'][x['i']]
                gap = t-approved.get('onset',x['q'])
                # An independently read WiFi arc and a straight GOOD ribbon
                # may cross at one end key, but cannot be the same mark.
                distinct = (x['slide'].get('shape')=='wifi' and
                            approved.get('source') in ('strip','arrival') and
                            approved.get('grade') in ('CRITICAL_PERFECT','GREAT') and
                            approved.get('score',0.)>.94 and gap>.088)
                return abs(t-x['q'])<.45 or (abs(gap)<.34 and not distinct)
            if any(clashes(x) for x in lane):
                continue
            frames,probs,reply,pos,_,_=reading
            vote_trace=dict(letter=probs.argmax(1).tolist(),confidence=probs.max(1).round(5).tolist(),
                            early=dict(head=vote['early_head'],offset=pos,
                                       signal=reply[0].round(4).tolist(),
                                       phase=reply[1].round(4).tolist(),glyph=reply[2].round(4).tolist()))
            _store(j,r,frames,(vote,[],vote_trace))


def _center_strips(net, tiles):
    """Retry the original model with the surroundings of the strip masked."""
    images = []
    for tile in tiles:
        for edge in (22, 26):
            reduced = np.asarray(tile).copy()
            reduced[:edge] = reduced[-edge:] = 0
            images.append(_tensor(Image.fromarray(reduced), (108, 48)))
    scores, = net.temporal['strip'](_batch(images))
    return scores.reshape(len(tiles),2,4)


def _apply_tail_checks(j):
    # Follow the ordinary strip, arrival, branch and early-rail checks.
    # Preserve accepted grades and never duplicate a nearby TAP or another tail.
    for r in j['rows']:
        if 'slide' not in r:
            continue
        trace = r.get('sequence_trace') or {}
        vote = trace.pop('_tail_candidate', None)
        check = trace.get('tail_check')
        if not check:
            continue
        current = j['final'][r['i']]
        timing = set(check.get('timing_frames',()))
        if (current['grade'] in ('GREAT','GOOD') and current.get('source') in ('strip','arrival')
                and len(timing.intersection(current.get('track',())))>=3
                and not (vote and vote.get('strip_method')=='printed_grade'
                         and vote['grade']==current['grade'])):
            # A red timing banner alone can give the unmasked model a high
            # GREAT score even when the small word underneath says GOOD.
            check['blocked'] = current['grade']
            reason = check.get('reason') or '星星快慢条与等级小字冲突'
            j['final'][r['i']] = _uncertain(r,reason)
        elif current['grade']=='UNCERTAIN':
            if vote:
                j['final'][r['i']] = vote
                check['applied'] = True
            elif check.get('reason'):
                current['reason'] = check['reason']
        elif (vote and current['grade']==vote['grade'] and vote.get('direction')
              and not current.get('direction') and 'onset' in current
              and abs(current['onset']-vote['onset'])<=.12):
            current.update(direction=vote['direction'],slide_text=vote['slide_text'])
            check['direction_only'] = True


def _read_tails(j, batch, net, mr, spans, fps):
    expanded = []
    for r in batch:
        angle = direction(r['slide'])
        if ('strip' not in net.temporal or angle is None or r['label'] not in tuple('12345678') or
                r['slide'].get('stack_ids')):
            _store(j, r, r['times'], (_uncertain(r, '滑尾形状未知、叠星或缺少判定条模型'), [], {}))
            continue
        times = _times(r['q'], [k/30 for k in range(-15, 24)], j['window'])
        expanded.append(dict(r, times=times, angle=angle))
    if not expanded:
        return
    images = mr.frames(j['m'], j['area'], expanded, tile_fn=strip)
    for r in expanded:
        i = r['i']
        stamps = r['times']
        tiles = [images[i, k] for k in range(len(stamps))]
        chips = [_tensor(tile, (108, 48)) for tile in tiles]
        probabilities, = net.temporal['strip'](_batch(chips))
        result = read_strip(r, stamps, probabilities, spans[i], fps)
        if '_r16' in j and result[0]['grade']=='UNCERTAIN':
            j['_r16'].inspect('tail',r,tiles)
        if result[0]['grade'] in ('UNCERTAIN','GREAT','GOOD'):
            candidate = tail_feedback.inspect(r, stamps, tiles, probabilities, spans[i], fps,
                                              lambda subset: _center_strips(net, subset), result[2], result[0])
            if candidate:
                result[2]['_tail_candidate'] = candidate
        if ('arrival' in net.temporal and
                result[0]['grade'] in ('UNCERTAIN','CRITICAL_PERFECT')):
            block = _batch(chips)[None]
            response = net.temporal['arrival'](block)
            if 'ribbon' in net.temporal and r['kind']=='SLIDE' and result[0]['grade']=='UNCERTAIN':
                result[2]['_ribbon'] = tuple(y[0] for y in net.temporal['ribbon'](block))
            result[2]['_arrival'] = tuple(y[0] for y in response)
            if ('_r16' in j and result[0]['grade']=='UNCERTAIN' and j.get('scene')=='handcam'
                    and fps >= 18):
                j['_r16'].inspect('endpoint', r, result[0], tiles, probabilities, result[2]['_arrival'],
                                  spans[i], lambda subset: _center_strips(net, subset), result[2],
                                  j.get('judge_display', 'auto'))
        original = next(x for x in batch if x['i'] == i)
        _store(j, original, stamps, result)



def read_selected_tails(job, selected, net, mr, fps):
    """Re-read just the unresolved ribbons on a synchronized second view."""
    from timeline_frames import Sampler
    # Derive separation from the complete chart, *before* filtering to blanks.
    spans = neighbors(job['rows'])
    groups = []
    for row in job['rows']:
        if row['i'] not in selected:
            continue
        if not groups or row['q']-groups[-1][-1]['q']>2.5:
            groups.append([])
        groups[-1].append(row)
    stats = job['sampling']
    stats.update(tails_only=True, windows=len(groups), frames=0, bezel=bool(groups))
    start, end = job['window']
    for rows in groups:
        window = (max(start, rows[0]['q']-.70), min(end, rows[-1]['q']+1.))
        part = dict(job, rows=rows, window=window, sampling={})
        with Sampler(part, mr) as reader:
            for row in rows:
                if mr.stopped(job):
                    raise InterruptedError('NS_TASK_STOPPED')
                reader.prune(row['q'])
                _read_tails(part, [row], net, reader, spans, fps)
        _apply_arrival(part, spans, fps)
        _apply_tail_checks(part)
        stats['bezel'] &= bool(part['sampling'].get('bezel'))
        stats['frames'] += part['sampling'].get('frames',0)


def _runs(row, grade):
    trace = row.get('sequence_trace') or {}
    letters, scores = trace.get('letter', []), trace.get('confidence', [])
    times = row.get('sample_times', ())
    return [t for t,c,p in zip(times,letters,scores) if c==grade and p>=.90]



def _linked_candidate(r, stamps, levels, support, finder, span, signals):
    """Keep a disjoint earlier word only if the later GOOD gets its own onset."""
    if r['kind']!='TAP' or r.get('rivals') or not .098<=span[1]<.215:
        return None
    indices = np.flatnonzero((levels[:,2]>.91) & (support>.26) &
                             (np.asarray(stamps)<=r['q']+.019)).tolist()
    strong = _best_run(indices,stamps,.048)
    if len(strong)<2 or stamps[strong[0]]-r['q']>-.019:
        return None
    anchors = []
    for k in strong:
        hits = [dict(hit,frame=k+1) for hit in finder(k)]
        signals.extend(hits)
        clean = [h for h in hits if h['score']>.80 and _complete(h)]
        if len(clean)==1 and clean[0]['grade']=='GREAT':
            anchors.append(clean[0])
        if any(h['score']>=.68 and (h['grade']!='GREAT' or h.get('ambiguous')) for h in hits):
            return None
    if len(anchors)<2 or detector.overlap(anchors[0]['box'],anchors[1]['box'])<.40:
        return None
    box = max(anchors,key=lambda h:h['score'])
    return dict(noteId=r['i'],grade='GREAT',source='sequence',frame=box['frame'],
                onset=stamps[strong[0]],box=box['box'],box_score=box['score'],
                score=round(float(min(levels[k,2] for k in strong)),5),
                track=[k+1 for k in strong])


def _separate_arrows(j, before, now):
    """Split overlapping identical grades only at an independent direction change."""
    u,v = (j['final'][r['i']] for r in [before,now])
    if (v['grade'] not in ('PERFECT','GREAT','GOOD') or u['grade']!=v['grade']
            or v.get('source')!='sequence' or u.get('source')!='sequence'
            or min(v['score'],u['score'])<.96 or now['q']-before['q']<.085
            or now['q']-before['q']>.24 or abs(u['onset']-v['onset'])>.042):
        return False
    def choices(row, arrow):
        trace = row['sequence_trace']
        stamps = row['sample_times']
        active = j['final'][row['i']]
        verified = {}
        if not trace.get('timing'):
            return verified
        for hit in j['signals'][row['i']]:
            k = hit['frame']-1
            if k+1 not in active['track'] or hit['grade']!=active['grade'] or not _complete(hit):
                continue
            strong = hit['score']>=.82
            if not strong and hit['score']>=.75:
                # A partially occluded first box can still have a clear
                # grade and direction in both overlapping windows.
                other = now if row is before else before
                s = other['sequence_trace']
                c = detector.CLASSES.index(active['grade'])
                strong = (trace['letter'][k]==c and trace['confidence'][k]>.974 and
                          any(abs(t-stamps[k])<.001 and s['timing'][n]==arrow
                              and s['timing_strength'][n]>.963 and s['letter'][n]==c
                              and s['confidence'][n]>.974
                              for n,t in enumerate(other['sample_times']) if s.get('timing')))
            if (strong and trace['timing'][k]==arrow
                    and trace['timing_strength'][k]>.96 and trace['confidence'][k]>.88):
                verified[stamps[k]]=hit
        return verified
    late,early = choices(before,2),choices(now,1)
    if not late or not early:
        return False
    t0 = min(late)
    p = now['sequence_trace']
    starts = [t for k,t in enumerate(now['sample_times']) if t>t0+.002 and
              p['timing'][k]==1 and p['timing_strength'][k]>.94 and k+1 in v['track']]
    if not starts:
        return False
    t1 = starts[0]
    if (not .016<=t1-t0<=.085 or not .018<t0-before['q']<.168
            or not -.155<t1-now['q']<.018 or min(early)<t1 or max(late)>=t1):
        return False
    left = [n for n in u['track'] if before['sample_times'][n-1]<t1]
    right = [n for n in v['track'] if now['sample_times'][n-1]>=t1]
    if not left or len(right)<2:
        return False
    for vote, frames, stamps, start, direction, other in [
        (u,left,late,t0,'LATE',now),(v,right,early,t1,'FAST',before)]:
        hit = max(stamps.values(),key=lambda r:r['score'])
        vote.update(frame=hit['frame'],box=hit['box'],box_score=hit['score'],onset=start,
                    track=frames,direction=direction,split_from=other['i'])
    return True


def _lane_consistency(j):
    last = {}
    for row in j['rows']:
        if 'slide' in row:
            continue
        v = j['final'][row['i']]
        if v['grade']=='UNCERTAIN':
            continue
        prev = last.get(row['label'])
        last[row['label']] = row
        if not prev:
            continue
        u = j['final'][prev['i']]
        if u['grade']=='UNCERTAIN' or v['onset']-u['onset']>=.053:
            continue
        if v.get('split_from')==prev['i'] or _separate_arrows(j,prev,row):
            continue
        if (v['onset']<=u['onset']+.005 or (v['grade']==u['grade'] and
            calibrate.loss(row['kind'],v['grade']))):
            for r in (prev,row):
                j['final'][r['i']] = _uncertain(r,'同键时间重叠且没有独立切换点')

def _verify_link(j, row, prev):
    """Confirm a fast GOOD already visible at the left edge of the current crop."""
    result = j['final'][row['i']]
    if not result.pop('needs_transition', False):
        return
    times = row['sample_times']
    ok = False
    if prev is not None and .088 <= round(row['q']-prev['q'], 9) < .26:
        earlier = _runs(prev, 3)
        own = _runs(row, 3)
        common = sorted(set(earlier).intersection(own))
        if len(common) >= 2:
            onset = common[0]
            for stamp in sorted(set(earlier), reverse=True):
                if stamp < onset and onset-stamp<=.061:
                    onset = stamp
            past = [s for s in prev['sample_times'] if s<onset-.0001]
            delta = row['q']-onset
            from_prev = onset-prev['q']
            ok = (bool(past) and .062 <= delta <= .163 and -.014 <= from_prev <= .098 and
                  onset <= times[0]+.004 and onset-max(past)<.068 and
                  j['final'][prev['i']]['grade'] != 'GOOD')
            if ok:
                result['onset'] = onset
                result['linked_previous'] = prev['i']
                candidate = prev['sequence_trace'].get('before_good')
                if candidate and j['final'][prev['i']]['grade']=='UNCERTAIN':
                    end = prev['sample_times'][candidate['track'][-1]-1]
                    if .008 < onset-end < .065:
                        j['final'][prev['i']] = candidate
                        candidate['linked_next'] = row['i']
                        arrow = prev['sequence_trace'].get('timing',[])
                        if arrow and sum(arrow[k-1]==1 for k in candidate['track'])>=2:
                            candidate['direction']='FAST'
    if not ok:
        j['final'][row['i']] = _uncertain(row,'早绿与上颗判定之间缺少独立起点')



def _validate_rapid(j,row,prev):
    """Check a marginal onset in both of the adjacent temporal windows."""
    vote = j['final'][row['i']]
    early = vote.pop('early_word',False)
    late = vote.pop('after_word',None)
    if not (early or late):
        return
    def reject():
        j['final'][row['i']] = _uncertain(row,'缺少前后判定的独立切换点')
    if not prev or not .086<=row['q']-prev['q']<=.265:
        return reject()
    other = j['final'][prev['i']]
    if early and other['grade']==vote['grade']:
        if _separate_arrows(j,prev,row):
            return
        # There is only one visible grade sequence. Keep the time of the
        # first word, but do not assign the direction of a later hit to it.
        other.pop('direction',None)
        return reject()
    code=detector.CLASSES.index(vote['grade'])
    common=set(_runs(prev,code)).intersection(_runs(row,code))
    if len(common)<2 or min(abs(vote['onset']-t) for t in common)>.038:
        return reject()
    if early:
        earlier=prev['sequence_trace']
        first=min(common)
        if first-row['q']>-.040 or first-prev['q']<.024 or first-prev['q']>.124:
            return reject()
        if (other['grade'] not in ('CRITICAL_PERFECT','PERFECT') or
                not .021<first-other['onset']<.155 or vote.get('direction')!='FAST'):
            return reject()
        before=[(t,c) for t,c,p in zip(prev['sample_times'],earlier['letter'],earlier['confidence'])
                if t<first and first-t<.066 and p>.88]
        if not before or before[-1][1]!=detector.CLASSES.index(other['grade']):
            return reject()
        vote['onset']=first
    else:
        if (other['grade']!=late or other.get('source')!='sequence' or
                not .080<vote['onset']-other['onset']<.232 or
                other['onset']>=row['q']+.022 or vote.get('direction')!='LATE'):
            return reject()
    vote['linked_previous']=prev['i']


def _verify_links(j):
    recent = {}
    for row in j['rows']:
        if 'slide' in row:
            continue
        key = row['label']
        _validate_rapid(j,row,recent.get(key))
        _verify_link(j,row,recent.get(key))
        recent[key] = row
    # An on-time GOOD may be the next note's early word. Admit it only
    # when both windows independently show a blank and a fresh GOOD.
    following = {}
    for row in reversed(j['rows']):
        if 'slide' in row:
            continue
        nxt = following.get(row['label'])
        following[row['label']] = row
        candidate = row.get('sequence_trace',{}).pop('_good_pair',None)
        if (candidate and nxt and j['final'][row['i']]['grade']=='UNCERTAIN' and
                _separate_loss_words(nxt,j['final'][nxt['i']],row,candidate)):
            j['final'][row['i']] = candidate


def _separate_loss_words(row, value, previous, earlier):
    """Two same-key losses need a visible break between the two word tracks."""
    grade = value.get('grade')
    if (grade not in ('GREAT', 'GOOD') or earlier.get('grade') != grade or
            row.get('label') not in tuple('12345678') or row['label'] != previous.get('label') or
            row['i'] == previous['i'] or not .088 <= round(row['q']-previous['q'], 9) < .130):
        return False
    c = detector.CLASSES.index(grade)
    for r, v, other in ((previous, earlier, row), (row, value, previous)):
        track = v.get('track', [])
        times = r.get('sample_times', [])
        s = r.get('sequence_trace', {})
        if (r['kind'] != 'TAP' or 'slide' in r or r.get('rivals') or s.get('flat_before_key') or
                any(n['noteId'] != other['i'] and previous['q']-.088 < n.get('q',r['q']) < row['q']+.088
                    for n in r.get('nearby', ())) or
                v.get('noteId') != r['i'] or v.get('source') != 'sequence' or
                v.get('score', 0) < .975 or v.get('box_score', 0) < .85 or
                not v.get('box') or not _complete(v) or v.get('frame') not in track or
                len(track) < 3 or not 1 <= track[0] <= track[-1] <= 13 or
                track != list(range(track[0], track[-1]+1)) or len(times) != 13 or
                any(len(s.get(k, ())) != 13 for k in ('letter', 'confidence', 'support'))):
            return False
        if (v.get('onset') != times[track[0]-1] or abs(v['onset']-r['q']) > .065 or
                any(not .012 <= b-a <= .052 for a,b in zip(times,times[1:])) or
                any(s['letter'][k-1] != c or s['confidence'][k-1] < .94 or
                    s['support'][k-1] < .75 for k in track)):
            return False
    if (round(value['onset']-earlier['onset'], 9) < .088 or
            detector.overlap(value['box'], earlier['box']) < .50):
        return False
    # Both windows must see the same blank PTS, not just a dip in ownership.
    end = previous['sample_times'][earlier['track'][-1]-1]
    start = value['onset']
    if not .035 <= start-end <= .105:
        return False
    gap = None
    for r in (previous, row):
        times, s = r['sample_times'], r['sequence_trace']
        if end not in times or start not in times:
            return False
        a, b = times.index(end), times.index(start)
        if (b <= a+1 or s['support'][b if r is previous else a] > .20 or
                any(s['letter'][k] != c or s['confidence'][k] < .90 for k in (a,b)) or
                any(s['letter'][k] != 5 or s['confidence'][k] < .95 or s['support'][k] > .15
                    for k in range(a+1,b))):
            return False
        if gap is not None and times[a+1:b] != gap:
            return False
        gap = times[a+1:b]
    return True


def distinct_repeats(row, value, previous, earlier):
    if value.get('split_from')==previous['i'] and earlier.get('split_from')==row['i']:
        return True
    if value.get('source') != 'sequence' or earlier.get('source') != 'sequence':
        return False
    if value['grade'] in ('GREAT','GOOD'):
        return _separate_loss_words(row,value,previous,earlier)
    if (value['grade']==earlier['grade']=='PERFECT' and row['kind']!='BREAK' and
            previous['kind']!='BREAK' and value.get('direction') and earlier.get('direction')
            and not row.get('rivals') and not previous.get('rivals') and
            min(value['score'],earlier['score'])>=.969 and
            min(value.get('box_score',0),earlier.get('box_score',0))>=.8 and
            .116<=row['q']-previous['q']<.251 and
            value['onset']-earlier['onset']>=.098 and
            all(len(v['track'])>=3 and -.06<v['onset']-r['q']<.093 and
                min(r['sequence_trace']['support'][:2])<.17 and
                max(r['sequence_trace']['support'])>.95 for v,r in
                    [(value,row),(earlier,previous)])):
        return True
    if value['grade']!='CRITICAL_PERFECT' or earlier['grade']!='CRITICAL_PERFECT':
        return False
    gap = row['q']-previous['q']
    if (gap<.106 or row.get('rivals') or previous.get('rivals') or
            min(value['score'],earlier['score'])<.975 or
            value['onset']-earlier['onset']<max(.074,gap-.061)):
        return False
    if not all(-.050 < vote['onset']-r['q'] < .089 for vote,r in [(value,row),(earlier,previous)]):
        return False
    if not (len(value['track'])>=3 and len(earlier['track'])>=3):
        return False
    support = row['sequence_trace']['support']
    start = value['track'][0]-1
    return bool(start and min(support[:start])<.2 and max(support[start:])>.88)


def _timing(signals, index, times, chart_time=None):
    """FAST and LATE can establish direction, never a grade by themselves."""
    candidates = [k for k,t in enumerate(times) if times[index]-.042 <= t < times[index]+.18]
    best = []
    for col, name in [(1,'FAST'),(2,'LATE')]:
        indices = [k for k in candidates if signals[k,col]>.92]
        run = _best_run(indices,times)
        if len(run)>=2 and max(signals[k,col] for k in run)>.97:
            best.append(name)
    if len(best)!=1:
        return
    other=1 if best[0]=='LATE' else 2
    if any(signals[k,other]>.94 for k in candidates):
        return
    # A late fragment can be followed by another hit's clearer FAST.
    # A conflicting arrow just before the word prevents that attribution.
    if chart_time is not None:
        dt = times[index]-chart_time
        if ((best[0]=='FAST' and dt>.082) or (best[0]=='LATE' and dt<-.049)):
            if any(times[index]-.113 <= t < times[index] and signals[k,other]>.91
                   for k,t in enumerate(times)):
                return
    return best[0]


def _feedback_vote(r, span, stamps, values, letters, fps):
    vote, color, _, mask, arrows = values
    c = int(vote.argmax())
    confidence = float(vote[c])
    if fps<15 or c>=4 or (c==1 and r['kind']!='BREAK'):
        return
    if confidence<(.98 if c<=1 else .975) or min(-span[0],span[1])<.069:
        return
    delay = np.asarray(stamps)-r['q']
    tint = max(c-1,0)
    eligible = ((color[:,tint]>.76) & (mask[:,1]>.57) &
                (delay>=max(span[0]+.033,-.129)) & (delay<=min(span[1]+.034,.27)))
    run = _best_run(np.flatnonzero(eligible).tolist(),stamps)
    if len(run)<(2 if not c else 3):
        return
    lo,hi = run[0],run[-1]
    if (stamps[hi]-stamps[lo]<max(.026,.74/fps) or
            max(color[run,tint])<.925 or max(mask[run,1])<.89):
        return
    if delay[lo] > min(.156,span[1]-.026) or (lo==0 and span[0]>-.28):
        return
    if delay[lo]<-.069 and c<=1:
        return
    if span[0]>-.25 and (lo==0 or min(mask[:lo,1])>.25):
        return
    if c and (r.get('rivals') or min(-span[0],span[1])<.167):
        return
    if max(letters[2:5])>.15 and (c==0 or np.argmax(letters)!=c):
        return
    if (np.any(color[run[0]:run[-1]+1,:3].max(1)>.85) and
            any(k!=tint and color[run[0]:run[-1]+1,k].max()>.85 for k in range(3))):
        return
    if c==0 and any(v[1:3].max()>.9 for k,v in enumerate(color)
                    if mask[k,1]>.72 and -.038<delay[k]<.162):
        return
    direction = _timing(arrows,lo,stamps)
    if c and not direction:
        return
    if r['kind']=='BREAK' and not c:
        if (lo<2 or not np.any(color[:lo,3]>.86) or direction or len(run)<3 or np.max(arrows[run,1:])>.51 or
                np.count_nonzero(arrows[run,0]>.90)<3):
            return
    # Timing must not be the following hit's better visible glyph.
    if c and ((direction=='FAST' and delay[lo]>.08) or
              (direction=='LATE' and delay[lo]<-.04)):
        return
    peak = max(run,key=lambda k:color[k,tint]*mask[k,1])
    grade = ['NORMAL','PERFECT','GREAT','GOOD'][c]
    result = dict(noteId=r['i'],grade=grade,frame=peak+1,score=round(confidence,5),
                  onset=stamps[lo],track=[k+1 for k in run],source='feedback',
                  effect=['yellow','pink','green'][tint])
    if direction:
        result['direction']=direction
    return result



def _corroborated(r, span, stamps, values, trace, signals, fps):
    """Combine a sequence with a second, independently trained lighting view."""
    if fps < 15 or r.get('rivals') or min(-span[0],span[1])<.069:
        return None
    votes, color, _, gate, arrows = values
    v = np.asarray(trace['votes'])
    c = int(v.argmax())
    fx = int(votes.argmax())
    normal = (fx==0 and votes[0]>.985 and r['kind']!='BREAK' and v[2:5].sum()<.090)
    dt = np.asarray(stamps)-r['q']
    if normal:
        if (c == 5 and (min(-span[0],span[1]) < .255 or r.get('nearby'))) or (
                c != 5 and v[:2].sum()<.57):
            return
        ok = (color[:,0]>.83) & (gate[:,1]>.61)
        ok &= (dt>=max(-.074,span[0]+.078)) & (dt<=min(.266,span[1]-.009))
        run = _best_run(np.flatnonzero(ok).tolist(),stamps,.073)
        if (len(run)<3 or stamps[run[-1]]-stamps[run[0]]<.051 or
                max(gate[run,1])<.96 or max(color[run,0])<.97):
            return
        start = run[0]
        # A separate active interval, a visible yellow effect and a full
        # temporal vote are all required, including when lettering is missing.
        if start<1 or min(gate[:start,1])>.29 or dt[start]>min(.214,span[1]-.057):
            return
        if min(-span[0],span[1])<.249:
            if v[:2].sum()<.94 or dt[start]>.115 or max(trace['support'])<.38:
                return
        region = (dt>=max(-.062,span[0]+.057)) & (dt<=min(.175,span[1]-.009))
        if not region.any() or color[region,1:3].max()>.70:
            return
        if any(h['grade'] not in ('CRITICAL_PERFECT','PERFECT') and h['score']>.62 for h in signals):
            return
        peak = max(run,key=lambda k:color[k,0]*gate[k,1])
        return dict(noteId=r['i'],grade='NORMAL',source='feedback',effect='yellow',
                    score=round(float(votes[0]),5),onset=stamps[start],frame=peak+1,
                    track=[k+1 for k in run],corroborated=True)
    # A single readable word can coincide with two or more independent
    # colour frames and a separate FAST/LATE sequence. Do not accept a
    # single-frame judgement on an isolated detector score.
    if (c not in (2,3) or v[c]<.979 or r['kind']=='BREAK' or min(-span[0],span[1])<.138
            or (fx!=c and (c!=2 or r['kind']!='HOLD'))):
        return
    tint = c-1
    letter = np.array(trace['letter'])
    strength = np.array(trace['confidence'])
    at = (letter==c) & (strength>.96) & (np.array(trace['support'])>.665)
    at &= (dt>max(-.108,span[0]+.116)) & (dt<min(.145,span[1]-.043))
    for k in np.flatnonzero(at).tolist():
        arrow = _timing(arrows,k,stamps)
        if (not arrow or (arrow=='FAST' and dt[k]>.086) or (arrow=='LATE' and dt[k]<-.044)):
            continue
        hits = [h for h in signals if h['frame']==k+1 and h['score']>.65]
        anchors = [h for h in hits if h['grade']==detector.CLASSES[c] and
                   h['score']>.80 and _complete(h)]
        ok = ((color[:,tint]>.78) & (gate[:,1]>.63) & (abs(dt-dt[k])<.085) &
              (dt>=span[0]+.057) & (dt<span[1]-.025))
        run = _best_run(np.flatnonzero(ok).tolist(),stamps)
        if (len(run)<2 or k not in run or max(color[run,tint])<.945 or
                stamps[run[-1]]-stamps[run[0]]<.023):
            continue
        if len(anchors)!=1 or len(hits)!=1:
            if (fx==c and float(votes[c])>.988 and v[c]>.985 and
                    len(run)>=3 and max(color[run,tint])>.985 and
                    min(color[run,tint])>.91 and min(gate[run,1])>.71 and
                    (not hits or all(h['grade']==detector.CLASSES[c] and _complete(h) for h in hits))
                    and run[0]>0 and min(gate[:run[0],1])<.15 and
                    (arrow=='FAST' and dt[run[0]]<.035 or arrow=='LATE' and dt[run[0]]>.015)):
                return dict(noteId=r['i'],grade=detector.CLASSES[c],frame=k+1,
                            source='feedback',effect='pink' if c==2 else 'green',
                            track=[z+1 for z in run],onset=stamps[run[0]],
                            score=round(float(votes[c]),5),direction=arrow,corroborated=True)
            continue
        box = anchors[0]
        return dict(noteId=r['i'],grade=box['grade'],frame=k+1,score=round(float(v[c]),5),
                    source='sequence',track=[k+1],onset=stamps[k],box=box['box'],
                    box_score=box['score'],direction=arrow,corroborated=True,
                    color_track=[z+1 for z in run])


def _touch_track(row, span, trace, finder):
    """Evaluate the same touch glyph at the two possible radial offsets."""
    times = row['times']
    q = row['q']
    if (min(-span[0],span[1])<.28 or trace['votes'][0]<.973 or
            row['kind']=='BREAK'):
        return
    chosen = [k for k,t in enumerate(times) if -.066 < t-q < min(.294,span[1]-.075)
              and trace['letter'][k]==0 and trace['confidence'][k]>.82
              and trace['support'][k]>.24]
    run = _best_run(chosen,times,.069)
    if (len(run)<2 or times[run[-1]]-times[run[0]]<.026
            or max(trace['support'][k] for k in run)<.70
            or max(trace['confidence'][k] for k in run)<.957):
        return
    hits = [dict(h,frame=k+1) for k in run for h in finder(k)]
    if any(h.get('ambiguous') or (h['grade']!='CRITICAL_PERFECT' and h['score']>=.66)
           for h in hits):
        return
    good = [h for h in hits if _complete(h) and h['grade']=='CRITICAL_PERFECT' and h['score']>=.69]
    if not good:
        return
    anchor = max(good,key=lambda h:h['score'])
    matching = {h['frame'] for h in good if detector.overlap(h['box'],anchor['box'])>.56}
    if len(matching)<2 and (anchor['score']<.80 or min(trace['confidence'][k] for k in run)<.91):
        return
    vote = dict(noteId=abs(row['i']),grade='CRITICAL_PERFECT',source='sequence',touch=True,
                frame=anchor['frame'],track=[k+1 for k in run],onset=times[run[0]],
                score=trace['votes'][0],box=anchor['box'],box_score=anchor['score'])
    return vote,hits,trace



def _occluded_great(row, span, stamps, values, trace, fps):
    """Recover a hand-covered pink hit with a clean FAST or LATE and a new pulse."""
    if (fps<18 or row['kind']!='TAP' or row.get('rivals') or min(-span[0],span[1])<.25):
        return
    scores,color,_,gate,arrows=values
    votes=trace['votes']
    if (scores[2]<.985 or votes[2]<.44 or np.argmax(votes[:5])!=2 or
            max(votes[0],votes[1],votes[3],votes[4])>.31):
        return
    delta=np.asarray(stamps)-row['q']
    eligible=(color[:,1]>.87)&(gate[:,1]>.28)&(delta>=-.112)&(delta<.195)
    run=_best_run(np.flatnonzero(eligible).tolist(),stamps,.058)
    if len(run)<5 or stamps[run[-1]]-stamps[run[0]]<.12:
        return
    lo,hi=run[0],run[-1]
    if (lo==0 or delta[lo]>.082 or min(gate[:lo,1])>.17 or
            np.sum((color[run,1]>.965)&(gate[run,1]>.91))<3):
        return
    area=(delta>=delta[lo]-.043)&(delta<=delta[hi])
    hits=np.flatnonzero((arrows[:,1:].max(1)>.975)&area)
    if len(hits)==0:
        return
    d=int(arrows[hits[0]].argmax())
    if (d==1 and delta[lo]>.025) or (d==2 and delta[lo]<-.023):
        return
    if (np.any(arrows[area,3-d]>.82) or np.any(color[area,2]>.77) or
            any(trace['letter'][k] in (3,4) and trace['confidence'][k]>.85 for k in run)):
        return
    if hits[0]<lo and gate[hits[0],1]>.30 and stamps[lo]-stamps[hits[0]]<=.041:
        lo=int(hits[0])
    index=max(run,key=lambda k:color[k,1]*gate[k,1])
    return dict(noteId=row['i'],grade='GREAT',source='feedback',frame=index+1,effect='pink',
                onset=stamps[lo],direction='FAST' if d==1 else 'LATE',
                track=[k+1 for k in run],score=round(float(scores[2]),5),corroborated=True)


def _align_effect(row, value, span, stamps, trace):
    """Move the border pulse to the leading frame of the confirmed effect."""
    if not value.get('direction') or value.get('split_from') or value.get('linked_previous'):
        return
    grade=value['grade']
    if grade not in ('PERFECT','GREAT','GOOD') or not calibrate.loss(row['kind'],grade):
        return
    if not trace.get('effect_type') or len(stamps)!=13 or row.get('rivals'):
        return
    direction=1 if value['direction']=='FAST' else 2
    onset=value['onset']
    d=np.asarray(stamps)-onset
    arrows=np.asarray(trace['timing'])
    timing=np.asarray(trace['timing_strength'])
    color=np.asarray(trace['effect_type'])
    strength=np.asarray(trace['effect_strength'])
    gate=np.asarray(trace['effect_active'])
    tint=('PERFECT','GREAT','GOOD').index(grade)
    if value.get('source')=='feedback':
        # The lamp can lead its on-screen FAST/LATE by one display refresh.
        # Only delay an otherwise blank frame. Keep a visible colour transition.
        if not value.get('corroborated') and len(value['track'])>=3:
            k=value['track'][0]-1
            later=next((m-1 for m in value['track'][1:] if stamps[m-1]>stamps[k]+.001),None)
            if (later is not None and stamps[later]-stamps[k]<.043 and arrows[k]==0
                    and arrows[later]==direction and timing[later]>.96 and
                    strength[k]<strength[later] and gate[k]<.86):
                value['onset']=stamps[later]
        return
    if (value.get('source')!='sequence' or min(-span[0],span[1])<.135 or
            (grade!='PERFECT' and not value.get('corroborated'))):
        return
    # A word under a glove may become legible only after the stars appear.
    pulse=(color==tint)&(strength>=.60)&(gate>.73)
    possible=np.flatnonzero(pulse & (d>=-.106)&(d<-.012)&
                            (np.asarray(stamps)>row['q']+max(-.094,span[0]+.11)))
    for k in possible:
        k=int(k)
        follow=[z for z in range(k,13) if d[z]<.04]
        distinct={stamps[m] for m in follow if pulse[m] and strength[m]>.84}
        if (k==0 or min(gate[:k])>.22 or len(distinct)<2 or
                not all(pulse[m] for m in follow) or
                not any(arrows[m]==direction and timing[m]>.93 for m in follow) or
                any(arrows[m]==3-direction and timing[m]>.84 for m in follow)):
            continue
        value['letter_onset']=value['onset']
        value['onset']=stamps[k]
        return


def _observe_feedback(j, notes, net, reader, spans, fps):
    from timeline_frames import panel
    if 'timing' not in net.temporal:
        return
    rows = [dict(r,times=list(r['sample_times'][:13])) for r in notes
            if r['label'] in tuple('12345678') and
            not r['sequence_trace'].get('late_resample')]
    for r in notes:
        r.pop('_letter_chips',None)
        r.pop('_characters',None)
    if not rows:
        return
    images = reader.frames(j['m'],j['area'],rows,tile_fn=panel)
    traces = {r['i']: r['sequence_trace'] for r in rows}
    for pos in range(0,len(rows),18):
        batch = rows[pos:pos+18]
        if 'impact' in net.temporal:
            _impact_features(net, batch, images, spans, traces)
            chars, = net.temporal['glyph'](np.concatenate([r.pop('_characters') for r in batch]))
            for idx,r in enumerate(batch):
                r['sequence_trace']['_glyph'] = chars[idx*13:(idx+1)*13]
        clips = np.stack([_batch([_tensor(images[r['i'],k], (64,96)) for k in range(13)])
                          for r in batch])
        timing, = net.temporal['timing'](np.ascontiguousarray(clips[:,:,:,:64].reshape(-1,3,64,64)))
        timing = timing.reshape(-1,13,3)
        feedback = None
        if 'feedback' in net.temporal and j.get('sampling',{}).get('bezel'):
            geo = np.array([geometry(r,spans[r['i']]) for r in batch],np.float32)
            geo[:,:,3] = [[float(r['kind']=='BREAK')] for r in batch]
            feedback = net.temporal['feedback'](clips,geo)
        for idx,r in enumerate(batch):
            i = r['i']
            active = j['final'][i]
            stamps = r['times']
            trace = r['sequence_trace']
            if '_r16' in j and active['grade']=='UNCERTAIN' and r['kind'] in ('TAP','BREAK'):
                context = None
                if (feedback is not None and j.get('scene')=='handcam' and fps>=18
                        and j.get('judge_display')!='text' and trace.get('_rim') is not None):
                    context = (active, spans[i], tuple(z[idx] for z in feedback)+(timing[idx],),
                               trace['_rim'], j['signals'][i])
                j['_r16'].inspect('panel', r, images, context)
                if i in j['_r16'].conflicts:
                    trace['optical_conflict'] = j['_r16'].conflicts[i]
            arrows = timing[idx]
            trace['timing'] = arrows.argmax(1).tolist()
            trace['timing_strength'] = [round(float(x),4)for x in arrows.max(1)]
            if active['grade'] in ('PERFECT','GREAT','GOOD') and active.get('source')!='word_track':
                k = active['track'][0]-1
                direction = _timing(arrows,k,stamps,r['q'])
                if direction:
                    active['direction'] = direction
            if feedback is None:
                continue
            values = tuple(z[idx] for z in feedback)+(arrows,)
            vote, color, _, gate, _ = values
            trace['effect_votes'] = [round(float(z),5) for z in vote]
            trace['effect_type'] = color.argmax(1).tolist()
            trace['effect_strength'] = [round(float(z),4) for z in color.max(1)]
            trace['effect_active'] = [round(float(z),4) for z in gate[:,1]]
            if active['grade']!='UNCERTAIN':
                continue
            choice = _feedback_vote(r,spans[i],stamps,values,trace['votes'],fps)
            if choice:
                trace['proposal'] = choice
            corroborated = _corroborated(r,spans[i],stamps,values,trace,j['signals'][i],fps)
            if not corroborated:
                corroborated = _occluded_great(r,spans[i],stamps,values,trace,fps)
            if corroborated:
                trace['corroborated'] = corroborated


def _apply_feedback(j):
    signals = [r for r in j['rows'] if 'slide' not in r and r['label'] in tuple('12345678')]
    blank = sum(r['sequence_trace']['votes'][5]>.85 for r in signals)
    hidden = len(signals)>=20 and blank>.73*len(signals)
    j['sampling']['hidden_letters'] = hidden
    for r in signals:
        i = r['i']
        trace = r['sequence_trace']
        choice = trace.pop('proposal',None)
        corroborated = trace.pop('corroborated',None)
        if j['final'][i]['grade']=='UNCERTAIN' and not hidden and corroborated:
            j['final'][i] = corroborated
            continue
        if not choice or j['final'][i]['grade']!='UNCERTAIN':
            continue
        if choice['grade']=='GREAT' and trace.get('optical_conflict') and trace['votes'][5]>=.75:
            # A pending colour-only proposal cannot borrow a different lamp/direction.
            continue
        if hidden:
            if trace['votes'][5]<.75:
                continue
        else:
            # On a lettered display the feedback reader can corroborate a
            # normal hit, but must not manufacture a missing letter loss.
            if choice['grade']=='NORMAL':
                if (sum(trace['votes'][:2])<.75 or r['kind']=='BREAK' or len(choice['track'])<3):
                    continue
            else:
                code = detector.CLASSES.index(choice['grade'])
                if (code in (2,3) and trace['votes'][code]>.865 and choice['score']>.989
                        and len(choice['track'])>=5 and choice.get('direction')
                        and not r.get('nearby') and not r.get('rivals')
                        and r['kind']!='BREAK' and sum(t>.98 and u!=0 for t,u in
                                zip(trace['timing_strength'],trace['timing']))>=3):
                    j['final'][i] = choice
                    continue
                if (trace['votes'][code]<.83 or choice['score']<.979 or
                        (r.get('nearby') and trace['votes'][code]<.96) or
                        not any(s==code and p>.70 for s,p in zip(trace['letter'],trace['confidence']))):
                    continue
        j['final'][i] = choice


def analyze(j, net, mr, fps, predict, delayed):
    from timeline_frames import Sampler, batches
    spans = neighbors(j['rows'])
    angles = {r['i']:direction(r['slide']) for r in j['rows']
              if r.get('slide',{}).get('stack_ids')}
    j['temporal_models'] = net.temporal_info
    routes={}
    for row in j['rows']:
        origin=row.get('slide',{}).get('head_id')
        if origin:
            routes.setdefault(origin,[]).append(row)
    with Sampler(j,mr) as reader:
        for batch in batches(j['rows']):
            if mr.stopped(j):
                raise ValueError('NS_TASK_STOPPED · ONNX 已取消，未提交不完整测试。')
            reader.prune(batch[0]['q'])
            _observe_early(j,batch,net,reader,spans,fps,routes)
            notes = [r for r in batch if 'slide' not in r]
            tails = [r for r in batch if 'slide' in r]
            if notes:
                _read_notes(j, notes, net, reader, spans, fps, predict, delayed)
                _observe_feedback(j,notes,net,reader,spans,fps)
            if tails:
                _read_tails(j, tails, net, reader, spans, fps)
                _read_branches(j, tails, net, reader, angles)
    _verify_links(j)
    _apply_feedback(j)
    _apply_arrival(j, spans, fps)
    _apply_branches(j, spans, fps)
    _apply_early(j, spans)
    _apply_tail_checks(j)
    _apply_bloom(j, spans, fps)
    for row in j['rows']:
        if 'slide' not in row:
            _align_effect(row,j['final'][row['i']],spans[row['i']],row['sample_times'],row['sequence_trace'])
    _lane_consistency(j)


def _impact_vote(row, span, times, trace, pulse, glyph, hidden, fps):
    """Use a separate onset detector to disambiguate broken or partial tracks.

    An impact alone never awards a grade. Require corroboration from the
    visible letters or the effect colour and from the temporal classifiers.
    """
    if fps<15 or row['label'] not in tuple('12345678') or len(times)!=13:
        return
    prev,nxt=span
    if min(-prev,nxt)<.079 or 'votes' not in trace:
        return
    grade,onsets,state,direction=pulse
    c=int(grade.argmax())
    if c==5 or grade[c]<.957 or (c==1 and row['kind']!='BREAK'):
        return
    v=np.asarray(trace['votes'])
    word=np.asarray(trace['letter'])
    prob=np.asarray(trace['confidence'])
    support=np.asarray(trace['support'])
    arrows=np.asarray(trace.get('timing',[0]*13))
    certainty=np.asarray(trace.get('timing_strength',[0]*13))
    fb=np.asarray(trace.get('effect_votes',[0.]*6))
    tone=np.asarray(trace.get('effect_type',[3]*13))
    power=np.asarray(trace.get('effect_strength',[0.]*13))
    gate=np.asarray(trace.get('effect_active',[0.]*13))
    br=row['kind']=='BREAK'
    isloss=bool(c)
    delta=np.asarray(times)-row['q']
    t=int(onsets.argmax())
    onset=times[t]
    dt=delta[t]
    if not (max(-.128,prev+.049)<=dt<min(.255 if c==4 else .192,nxt-.018)):
        return
    if (c==4 and dt<.077) or (c in (0,1) and dt>.132):
        return
    tight=min(-prev,nxt)<.18
    if tight and (dt<-.075 or dt>.083):
        return
    dist=np.abs(np.asarray(times)-onset)
    if (sum(onsets[dist<.045])<(.75 if tight else .59) or
            not any(state[k,1]>.41 for k in range(13) if dist[k]<.045)):
        return
    mask=(delta>=max(-.131,prev+.047,dt-.049)) & (delta<=min(.295,nxt-.009,dt+.173))
    if len(set(np.asarray(times)[mask]))<2:
        return
    # A separate sharp turn from FAST to LATE can coexist with a broken
    # counter arc. Check only the samples belonging to the new onset.
    good_dir=(certainty>=.925)&(arrows!=0)&mask
    d=int(direction.argmax())
    if d and (direction[d]<.885 or not np.any(good_dir&(arrows==d)) or np.any(good_dir&(arrows==3-d))):
        d=0
    if d and ((d==1 and dt>.082) or (d==2 and dt<-.049)):
        d=0
    matched=(word==c)
    sure=(glyph[:,c]>.92)
    if not c and not br:
        matched=matched|(word==1)
        sure=(glyph[:,:2].sum(1)>.93)
    has_word=mask&matched&(prob>.84)
    strong=has_word&sure
    tint=max(0,c-1)
    has_color=mask&(tone==tint)&(power>.82)&(gate>.56)
    letter_frame=strong&(dist<=.080)
    # Count distinct frames even when a low-rate input repeats one PTS.
    def count(chosen):
        return len(set(np.asarray(times)[chosen].tolist()))
    streak=count(strong)
    signal=count(has_color)
    if not c:
        if (max(v[2:5])>.24 or max(fb[2:5])>.29 or
                (br and (v[1]>.16 or fb[1]>.22))):
            return
        if br and np.any(good_dir):
            return
        if np.any(mask & (dist<=.071) & (word>=1+int(not br)) & (word<=4) & (prob>.81)):
            return
        text=(not hidden and v[:1 if br else 2].sum()>.81 and streak>=2 and
              np.any(letter_frame) and max(support[strong])>.62)
        colored=(fb[0]>.89 and signal>=3 and np.any(has_color&(dist<=.071)) and
                 (not br or (fb[0]>.975 and grade[0]>.98 and np.max(gate[has_color])>.95)))
        if not text and not colored:
            return
        if tight and (onsets[t]<.37 or grade[0]<.978 or state[t,1]<.57 or
                      dt-prev<.076 or nxt-dt<.050):
            return
        if hidden and (not colored or v[5]<.80 or grade[0]<.979):
            return
        frames=strong if text else has_color
    else:
        if c==4:
            if not (v[4]>.95 and streak>=2 and np.any(letter_frame) and not tight and prev<-.24):
                return
        elif hidden:
            if (v[5]<.81 or fb[c]<.88 or signal<2 or not d or grade[c]<.976 or
                    not np.any(has_color&(dist<.071))):
                return
            if c==1 and (not br or not np.any(good_dir&(dist<.058)) or
                         (tight and (count(good_dir)<2 or onsets[t]<.43))):
                return
        else:
            letters=(v[c]>.73 and np.any(letter_frame) and streak>=2 and
                     (d or (grade[c]>.982 and v[c]>.91)))
            fracture=(d and grade[c]>.981 and v[c]>.82 and onsets[t]>.45
                      and np.any(strong&(prob>.91)&(glyph[:,c]>.96)&(arrows==d)&(certainty>.94)&(dist<.04)))
            colored=(c in (2,3) and fb[c]>.986 and grade[c]>.978 and signal>=4
                     and np.any(has_color&(dist<.063)) and (d or (v[c]>.69 and streak>=1)))
            if not letters and not fracture and not colored:
                return
            if c==1 and (not d or not br):
                return
            if tight and (not d or onsets[t]<.41 or not np.any(strong&(dist<.052))):
                return
        frames=strong if np.any(letter_frame) else has_color
    subset=list(map(int,np.flatnonzero(frames)))
    if not subset:
        return
    first=min(subset,key=lambda k:dist[k])
    if abs(times[first]-onset)>.084:
        return
    if isloss and (abs(times[first]-onset)>.048 or not frames[t]):
        onset=times[first]
    v0=dict(noteId=row['i'],grade=('NORMAL','PERFECT','GREAT','GOOD','MISS')[c],
            source='impact',frame=first+1,track=[k+1 for k in subset],
            score=round(float(grade[c]),5),onset=float(onset))
    if d and c in (1,2,3):
        v0['direction']='FAST' if d==1 else 'LATE'
    return v0


def _strike_geometry(row, span):
    """Represent duplicate source frames without absolute song time."""
    dt = np.asarray(row['sample_times']) - row['q']
    return np.stack([
        np.clip(dt * 6, -1., 1.),
        np.clip((dt - span[0] - .11) * 6, -1., 1.),
        np.clip((span[1] - dt - .11) * 6, -1., 1.),
        np.full(len(dt), float(row['kind'] == 'BREAK')),
        np.clip(np.diff(dt, prepend=dt[0]) * 25, 0., 1.4),
    ], axis=1).astype(np.float32)


def _impact_features(net, chunk, panels, spans, trace_by_id):
    """Align the letter area with the same key and timestamp on the rim."""
    images, geometry0 = [], []
    for row in chunk:
        i = row['i']
        letters = row.pop('_letter_chips')
        rim = np.stack([_tensor(panels[i,k], (80,40)) for k in range(13)])
        images.append(np.concatenate([letters, rim], axis=2))
        geometry0.append([v[:3] + [float(row['kind']=='BREAK'), v[3]] for v in geometry(row, spans[i])])
    pixels = _batch(images)
    features = np.asarray(geometry0, dtype=np.float32)
    scores = net.temporal['impact'](pixels, features)
    strike = None
    if 'strike' in net.temporal:
        relative = np.stack([_strike_geometry(r, spans[r['i']]) for r in chunk])
        strike = net.temporal['strike'](pixels, relative)
    motion = net.temporal['motion'](pixels, features) if 'motion' in net.temporal else None
    contact = net.temporal['contact'](pixels) if 'contact' in net.temporal else None
    rim = None
    if 'rim' in net.temporal:
        # Only the last sixteen rows of the panel contain the physical lamp.
        band = np.ascontiguousarray(pixels[:, :, :, -16:])
        if np.any(band):
            rim = net.temporal['rim'](band)
    for z, row in enumerate(chunk):
        trace = trace_by_id[row['i']]
        if rim is not None:
            trace['_rim'] = (tuple(a[z] for a in rim), images[z][:, :, -16:].transpose(0,2,3,1).copy())
        if strike is not None:
            trace['_strike'] = tuple(a[z] for a in strike)
        trace['_pulse'] = tuple(a[z] for a in scores)
        if contact is not None:
            trace['_contact'] = tuple(a[z] for a in contact)
        if motion is not None:
            trace['_motion'] = tuple(a[z] for a in motion)


def _separate_contacts(row, vote, previous, earlier):
    """Do not use a frame in the previous same-grade track as a new hit."""
    if (vote['grade'] != earlier['grade'] or
            vote['grade'] not in ('PERFECT', 'GREAT', 'GOOD', 'MISS') or
            (vote.get('direction') and earlier.get('direction') and
             vote['direction'] != earlier['direction'])):
        return True
    # Keep the sign: an earlier flash cannot be a later independent hit.
    dt = round(vote['onset'] - earlier['onset'], 9)
    if dt >= .088:
        return True
    if dt < .057:
        return False
    # Use only a later frame that already supported the new onset. Never
    # advance a flash by a fixed amount to bypass the duplicate check.
    supported = row['sequence_trace'].get('new_hit', {}).get('onset', [])
    stamps = row['sample_times']
    end = max(previous['sample_times'][f-1] for f in earlier.get('track', [earlier['frame']]))
    valid = [f for f in vote['track'] if f <= len(supported) and
             stamps[f-1] > end and 0 < stamps[f-1]-vote['onset'] <= .052 and
             round(stamps[f-1]-earlier['onset'], 9) >= .088 and supported[f-1] >= .20]
    if not valid:
        return False
    anchor = min(valid)
    vote.update(frame=anchor, onset=stamps[anchor-1],
                track=[f for f in vote['track'] if f >= anchor])
    return True


def _refine_key_time(row, decision, span, pulse, motion, contact):
    """Restore a visible first contact lost under a later hand occlusion."""
    if (not contact or not motion or min(-span[0],span[1]) < .15 or
            'onset' not in decision or decision.get('linked_previous') or
            decision.get('split_from')):
        return
    grade = decision['grade']
    cost = calibrate.loss(row['kind'],grade)
    if contact['grade'] != (grade if cost else 'NORMAL'):
        return
    if (contact.get('direction') and decision.get('direction') and
            contact['direction'] != decision['direction']):
        return
    t = row['sample_times']
    estimate = contact['onset']
    shift = decision['onset']-estimate
    if not .048 < shift < (.116 if cost else .193):
        return
    _, position, _, _ = pulse
    scores, starts, phase, _, _ = motion
    second = (starts[:,int(scores.argmax())] * phase[:,1]).argmax()
    if (abs(estimate-t[int(position.argmax())]) > .034 or
            abs(estimate-t[int(second)]) > .052):
        return
    if estimate-row['q'] < span[0]+.088 or estimate-row['q'] > span[1]-.041:
        return
    decision.update(original_onset=decision['onset'], onset=estimate)
    return True


def _inner_feedback(row, span, fps):
    """Corroborate a strike when FAST and LATE change the text colour."""
    s = row.get('sequence_trace') or {}
    if (fps < 18 or row.get('kind') not in ('TAP', 'HOLD') or 'slide' in row or
            not s.get('_strike') or not row.get('_votes') or 'effect_votes' not in s):
        return
    # Keep late MISS text from inheriting the previous key light.
    if any(g == 4 and score >= .90 for g, score in
           zip(s['letter'][-5:], s['confidence'][-5:])):
        return
    pulse,motion,contact=row['_votes']
    if not pulse or not motion or not contact:
        return
    effects=np.asarray(s['effect_votes'])
    c=int(effects.argmax())
    if c not in (0,2,3):
        return
    t=np.asarray(row['sample_times'],dtype=np.float64)
    if len(t)!=13 or not np.all(np.isfinite(t)) or np.any(np.diff(t)<0):
        return
    delta=t-row['q']
    if min(-span[0],span[1])<.100:
        return
    band=np.asarray(s['effect_type'])
    strength=np.asarray(s['effect_strength'])
    active=np.asarray(s['effect_active'])
    if c:
        support = (s['_strike'][0][c],pulse[0][c],motion[0][c+1])
    else:
        support = (sum(s['_strike'][0][:2]),sum(pulse[0][:2]),sum(motion[0][:2]))
    votes = np.asarray(support)
    if (effects[c]<.87 or np.sum(votes>.74)<2 or max(votes)<.93):
        return
    # Keep only the new flash inside this key's chart window.
    mask=((band==max(c-1,0)) & (strength>.74) & (active>.50)
          & (delta>=max(-.12,span[0]+.045)) & (delta<=min(.277,span[1]+.026)))
    run = _best_run(np.flatnonzero(mask).tolist(),t)
    if len(run)<2 or len(np.unique(t[run]))<2:
        return
    a,b=run[0],run[-1]
    if t[b]-t[a]<max(.023,.73/fps) or np.max(strength[run])<.90:
        return
    if np.max(active[run])<.8 and not (c and len(run)>=3 and np.min(votes)>.8
                                     and min(-span[0],span[1])>.34 and effects[c]>.96):
        return
    if delta[a] > min(.208,span[1]-.018) or (span[0]>-.21 and a==0):
        return
    if min(-span[0],span[1])<.18 and (delta[a]<-.09 or delta[a]>.108):
        return
    if c==0:
        if any(x>.25 for x in s['votes'][2:5]) or min(-span[0],span[1]) < .22:
            return
        if np.any(((band==1)|(band==2)) & (strength>.9) & (active>.6)):
            return
    if (np.any((band!=max(c-1,0)) & (band!=3) & (strength>.95) & (active>.89)
               & (delta>=-.035) & (delta<=.093))):
        return
    grade=('NORMAL',None,'GREAT','GOOD')[c]
    return dict(noteId=row['i'],grade=grade,source='inner_feedback',frame=b+1,
                onset=float(t[a]),track=[int(k+1) for k in run],
                score=round(float(min(effects[c],np.median(votes))),5))


def _inner_contacts(j, lanes, spans, fps):
    """Gate the colour-dependent path on a measured inner display."""
    if (j.get('letter_layout') or {}).get('radius') != .235:
        return
    for rows in lanes.values():
        for n, row in enumerate(rows):
            i = row['i']
            current = j['final'][i]
            # With colour-by-timing the glyph reader may see a red/blue
            # GREAT as PERFECT. Preserve boxed text and confirmed losses.
            if current['grade'] != 'UNCERTAIN' and not (
                    current['grade'] == 'PERFECT' and current.get('source') == 'sequence'
                    and not current.get('box') and row['kind'] != 'BREAK'):
                continue
            vote = _inner_feedback(row, spans[i], fps)
            if not vote or (current['grade'] != 'UNCERTAIN' and vote['grade'] == 'NORMAL'):
                continue
            for pos in (n-1,n+1):
                if pos < 0 or pos >= len(rows):
                    continue
                other = rows[pos]
                prior = j['final'][other['i']]
                if 'onset' not in prior:
                    continue
                gap = (pos-n) * round(prior['onset'] - vote['onset'], 9)
                if gap < .057 or (gap < .088 and vote['grade'] == prior['grade']):
                    break
                if gap < .19:
                    used = {other['sample_times'][k-1] for k in prior.get('track',[prior['frame']])}
                    if vote['onset'] in used:
                        break
            else:
                j['final'][i] = vote


def _apply_impact(j, fps):
    if 'impact' not in (j.get('temporal_models') or {}):
        return
    from motion_review import (observed_motion, occluded_feedback, fresh_contact,
                               distinct_flash, rim_contact, contact_time)
    hidden = j.get('sampling',{}).get('hidden_letters',False)
    spans = neighbors(j['rows'])
    lanes = {}
    for row in j['rows']:
        if 'slide' not in row and row['label'] in tuple('12345678'):
            lanes.setdefault(row['label'], []).append(row)
    for rows in lanes.values():
        rows.sort(key=lambda r:r['q'])
        proposals = {}
        for r in rows:
            i = r['i']
            s = r.get('sequence_trace') or {}
            pulse = s.pop('_pulse',None)
            glyph = s.get('_glyph')
            motion = s.pop('_motion', None)
            contacts = s.pop('_contact', None)
            rim, lamp = s.pop('_rim', (None, None))
            if pulse is None or glyph is None:
                continue
            r['_votes'] = (pulse, motion, contacts)
            r['_clock'] = rim
            decision = j['final'][i]
            times = r['sample_times']
            if decision['grade'] != 'UNCERTAIN':
                if hidden and motion is not None and occluded_feedback(r, spans[i], decision, pulse, motion):
                    j['final'][i] = _uncertain(r, '同键黄光未见本次独立击打')
                elif (contacts is not None and 'onset' in decision and
                      decision['onset']-times[int(pulse[1].argmax())]>.03):
                    early = fresh_contact(r, times, spans[i], s, pulse, glyph, motion, contacts, hidden, fps)
                    if _refine_key_time(r, decision, spans[i], pulse, motion, early):
                        s['first_contact'] = early
                continue
            v = _impact_vote(r, spans[i], times, s, pulse, glyph, hidden, fps)
            if v is None and motion is not None:
                v = observed_motion(r, times, spans[i], s, pulse, glyph, motion, hidden, fps)
                if v is not None:
                    s['moving_hit'] = dict(grades=np.round(motion[0],5).tolist(),
                                           starts=np.round(motion[1],4).tolist(),
                                           phases=np.round(motion[2],4).tolist())
            if v is None and contacts is not None:
                v = fresh_contact(r, times, spans[i], s, pulse, glyph, motion, contacts, hidden, fps)
                if v is None:
                    v = distinct_flash(r, times, spans[i], s, pulse, glyph, motion, contacts, hidden, fps)
                if v is None and rim is not None and j.get('sampling', {}).get('bezel'):
                    v = rim_contact(r, times, spans[i], s, pulse, glyph, motion,
                                    contacts, rim, lamp, hidden, fps)
                    if v:
                        s['lamp'] = dict(event=rim[0].round(4).tolist(),
                                         phase=rim[1].round(4).tolist(),
                                         hue=rim[2].round(4).tolist())
                if v:
                    s['contact'] = dict(event=contacts[0].round(4).tolist(),
                                        phase=contacts[1].round(4).tolist(),
                                        word=contacts[2].argmax(1).tolist(),
                                        hue=contacts[3].argmax(1).tolist())
            if v is None:
                continue
            proposals[i] = v
            s['new_hit'] = dict(grades=np.round(pulse[0],5).tolist(),onset=np.round(pulse[1],4).tolist(),
                                glyph=glyph.argmax(1).tolist(),strength=np.round(glyph.max(1),4).tolist())
        for pos,r in enumerate(rows):
            i = r['i']
            v = proposals.get(i)
            if v is None:
                continue
            separate = True
            for n in (pos-1,pos+1):
                if not 0<=n<len(rows):
                    continue
                other = rows[n]
                value = proposals.get(other['i']) or j['final'][other['i']]
                if value['grade']=='UNCERTAIN':
                    continue
                previous = value.get('onset')
                if previous is None:
                    previous = other['sample_times'][value['frame']-1]
                if n < pos and 'onset' in value and not _separate_contacts(r, v, other, value):
                    separate = False
                    break
                gap = (v['onset']-previous)*(pos-n)
                if gap<.057:
                    separate = False
                    break
                if gap<.19:
                    used = {other['sample_times'][k-1] for k in value.get('track',[value['frame']])}
                    novel = {r['sample_times'][k-1] for k in v['track']} - used
                    if not novel or (v['grade']==value['grade'] and v['onset'] in used):
                        separate = False
                        break
            if separate:
                j['final'][i] = v

        # Wait for the decisions in this lane to settle. A new time must
        # not cross a neighboring strike or outlive its supporting frame.
        for pos,r in enumerate(rows):
            evidence = r.get('_votes')
            rim = r.get('_clock')
            if not evidence:
                continue
            i = r['i']
            vote = j['final'][i]
            k = contact_time(r,vote,spans[i],*evidence,rim)
            if k is None:
                continue
            t = r['sample_times']
            delayed = t[k] > t[vote['frame']-1] + .0001
            if delayed and (vote['grade']!='NORMAL' or vote.get('box') or
                            vote['source']!='feedback'):
                continue
            if any((n-pos) * (j['final'][rows[n]['i']]['onset']-t[k]) < .056
                   for n in (pos-1,pos+1) if 0<=n<len(rows)
                   and 'onset' in j['final'][rows[n]['i']]):
                continue
            if delayed:
                # A verified new golden contact, after an older lamp.
                vote['previous_frame'] = vote['frame']
                vote['frame'] = k+1
                vote['track'] = [k+1]+[n for n in vote['track'] if n>k+1]
            vote['unadjusted_onset'] = vote['onset']
            vote['onset'] = t[k]
            r['sequence_trace']['contact_frame'] = k+1

    if not hidden:
        _confirm_native(j, lanes, spans)
    _moving_edges(j, lanes, spans, hidden)
    _inner_contacts(j, lanes, spans, fps)
    for row in j['rows']:
        glyph = (row.get('sequence_trace') or {}).pop('_glyph', None)
        if j.get('dual_second_pass') and glyph is not None:
            import dual_review
            dual_review.check_words(row,j['final'][row['i']],glyph)
        (row.get('sequence_trace') or {}).pop('_strike', None)
        row.pop('_clock', None)
        row.pop('_native', None)
        row.pop('_votes', None)


def _moving_edges(j, lanes, spans, hidden):
    from motion_review import moving_edge
    from strike_review import hidden_perfect, renewed_break
    for rows in lanes.values():
        def adjacent(index):
            if index<0 or index>=len(rows):
                return {}
            r = rows[index]
            v = j['final'][r['i']]
            t = r['sample_times']
            return dict(v, used=[t[m-1] for m in v.get('track',[])])
        for n,r in enumerate(rows):
            key = r['i']
            if '_votes' not in r or j['final'][key]['grade']!='UNCERTAIN':
                continue
            vote = moving_edge(r,spans[key],*r['_votes'],r.get('_clock'),
                               hidden,adjacent(n-1),adjacent(n+1))
            if vote is None and not hidden:
                args = (r, spans[key], *r['_votes'], r.get('_clock'), hidden, adjacent(n-1), adjacent(n+1))
                vote = cross_check(*args) or word_consensus(*args)
            if vote is None and hidden:
                after = adjacent(n+1)
                vote = hidden_perfect(r, spans[key], *r['_votes'], r.get('_clock'),
                                      hidden, adjacent(n-1), after)
                if (vote and after.get('grade')=='PERFECT' and 'onset' in after and
                        round(after['onset']-vote['onset'], 9)<.088):
                    later = rows[n+1]
                    if not renewed_break(r, later, vote, after):
                        continue
                    vote.update(restart_with=later['i'], paired_attack=True)
                    j['final'][later['i']]['paired_previous'] = key
            if vote is None:
                continue
            j['final'][key] = vote
            impact, motion, contact = r['_votes']
            trace = r['sequence_trace']
            if '_strike' in trace:
                grade, onset, event, phase, word, timing = trace['_strike']
                trace['strike'] = dict(grade=grade.round(4).tolist(), onset=onset.round(4).tolist(),
                                       event=event.round(4).tolist(), phase=phase.round(4).tolist(),
                                       letter=word.round(4).tolist(), timing=timing.round(4).tolist())
            trace['edge'] = dict(grade=impact[0].round(4).tolist(),
                                 onset=impact[1].round(4).tolist(),
                                 motion=motion[0].round(4).tolist(),
                                 event=contact[0].round(4).tolist(),
                                 phase=contact[1].round(4).tolist())


def short_strip(row,times,span,trace,response,hidden,fps):
    """Find a brief ribbon corroborated by a fresh arrival and its glyph."""
    if (row['kind']=='BREAK' or row['slide'].get('stack_ids') or
            len(times)!=39 or fps<18 or len(set(times))<23 or
            min(-span[0],span[1])<.304):
        return
    hit,stage,glyph = response
    c = 3 if hidden else 0
    if np.max(hit[:,c])<.903 or np.max(hit[:,1:3])>.39:
        return
    t = np.asarray(times)
    power = hit[:,c]*stage[:,1]
    k = int(power.argmax())
    if k<3 or k>32 or power[k]<.682:
        return
    dt = t[k]-row['q']
    if not max(-.25,span[0]*.49)<dt<min(.353,span[1]*.49):
        return
    raw = np.asarray(trace['letter'])
    confidence = np.asarray(trace['confidence'])
    rel = t-t[k]
    band = (rel>-.058)&(rel<.124)
    old = (rel<-.025)&(rel>-.21)
    new = (rel>.018)&(rel<.245)
    active = (hit[:,c]>.755)
    main = band & active
    if (not np.any(old & (stage[:,0]>.735)) or not np.any(new & (stage[:,2]>.585))
            or len(np.unique(t[main]))<2 or np.any(active & (np.abs(rel)>.182))):
        return
    if np.any(((raw==1)|(raw==2))&(confidence>.623)) or np.max(glyph[:,1:3])>.51:
        return
    if hidden:
        if (power[k]<.88 or hit[k,c]<.966 or abs(dt)>.115 or
                np.max(glyph[:,:3])>.28 or np.any((raw!=3)&(confidence>.68)) or
                not np.any(old&(stage[:,0]>.88)) or not np.any(new&(stage[:,2]>.85))):
            return
        support = main
    else:
        marks = (raw==0)&(confidence>.828)
        symbol = glyph[:,0]>.879
        zone=(rel>-.057)&(rel<.215)
        fresh = zone & (marks|symbol)
        match = zone & marks & symbol
        if not (np.any(match) or
                (hit[k,c]>.968 and np.any(zone&marks) and np.any(main&symbol))):
            return
        if (not np.any(fresh & (np.abs(rel)<.105)) or
                np.any((rel<-.115)&(marks|symbol)) or
                np.count_nonzero(main & (hit[:,c]>.868))<2):
            return
        support = fresh
    onset = k
    head = np.flatnonzero(main&(stage[:,1]>.64)&(rel<-.007))
    if len(head) and hit[head[0],c]>.84 and (hidden or support[head[0]]):
        onset = int(head[0])
    proof = np.flatnonzero(support & (t>=t[onset]))
    if not len(proof):
        return
    if not hidden:
        first = int(proof[0])
        if (t[first]-t[onset]>.046 and glyph[onset,0]<.34 and match[first]
                and hit[first,0]>.65 and stage[first,1]>.59):
            onset = first
    best = int(proof[0] if hidden else proof[(confidence[proof]*glyph[proof,0]).argmax()])
    return dict(noteId=row['i'],grade='NORMAL',source='arrival',frame=best+1,
                track=[int(z)+1 for z in proof],onset=times[onset],
                score=round(float(hit[k,c]),5),slide_shape=row['slide']['shape'])


def _paired_strips(rows, saved, span, fps):
    """Two orientations that appear together may occlude each other's edges."""
    if fps<18 or min(-span[0],span[1])<.37:
        return
    pair = []
    for row in rows:
        i = row['i']
        times, angle, whole, single = saved[i]
        if row['kind']=='BREAK' or row['slide'].get('shape')!='normal':
            return
        t = np.asarray(times)
        dt = t-row['q']
        zone = (dt>max(-.247,span[0]*.50))&(dt<min(.372,span[1]*.50))
        if (np.any(zone & (whole[:,1:3].max(1)>.58)) or
                np.any(zone & (single[:,1:3].max(1)>.60))):
            return
        mark = (whole[:,0]>.963)&(single[:,0]>.715)&zone
        first = np.flatnonzero(mark)
        if len(first)<2:
            return
        a = int(first[0])
        strong = mark & (t<t[a]+.126)
        if (len(np.unique(t[strong]))<2 or np.max(single[strong,0])<.826 or
                np.mean(single[strong,0])<.785 or np.max(whole[strong,0])<.974):
            return
        # Attach the first partially covered frame only if both independent
        # views agree. Earlier separate ribbons belong to another slide.
        halo = np.flatnonzero((t>=t[a]-.067)&(t<t[a])&zone&
                              (whole[:,0]>.887)&(single[:,0]>.79))
        if len(halo):
            a = int(halo[0])
        old = (t<t[a]-.001)&(dt>-.46)
        if (len(np.unique(t[old&(whole[:,3]>.87)]))<2 or
                np.any(old & (whole[:,0]>.884))):
            return
        best = int(np.argmax(single[:,0]*whole[:,0]*strong))
        vote = dict(noteId=i,grade='NORMAL',frame=best+1,source='branch_strip',
                    score=round(float(min(single[best,0],whole[best,0])),5),
                    onset=times[a],track=[int(h)+1 for h in np.flatnonzero(strong)],
                    slide_shape='normal',stacked=True)
        trace = dict(angle=angle,letter=whole.argmax(1).tolist(),
                     confidence=whole.max(1).round(5).tolist(),
                     isolated=single[:,0].round(5).tolist())
        pair.append((i,times,(vote,[],trace)))
    if (abs(pair[0][2][0]['onset']-pair[1][2][0]['onset'])<=.079 and
            max(p[2][0]['score'] for p in pair)>.942):
        return pair


def trail_end(row, times, span, trace, response, hidden, fps):
    """Resolve a single ending from its attack and decay, not a blank playfield."""
    if (
        fps < 18
        or len(times) != 39
        or len(set(times)) < 23
        or row['kind'] != 'SLIDE'
        or row['slide'].get('stack_ids')
        or min(-span[0], span[1]) < 0.32
    ):
        return
    t = np.asarray(times)
    hit, phase, glyph = response
    letters = np.asarray(trace['letter'])
    strength = np.asarray(trace['confidence'])
    text = (letters == 0) & (strength > 0.71)
    if (
        np.max(hit[:, 1:3]) > 0.37
        or np.max(glyph[:, 1:3]) > 0.49
        or np.any((letters > 0) & (letters < 3) & (strength > 0.68))
    ):
        return
    c = 3 if hidden else 0
    energy = hit[:, c] * phase[:, 1]
    k = int(energy.argmax())
    dt = t[k] - row['q']
    if (
        not 3 <= k <= 32
        or energy[k] < 0.41
        or hit[:, c].max() < 0.773
        or not max(-0.248, 0.49 * span[0]) < dt < min(0.326, 0.49 * span[1])
    ):
        return
    rel = t - t[k]
    fresh = (rel >= -0.054) & (rel < 0.129)
    peak = (hit[:, c] > 0.61) & fresh
    if (
        np.unique(t[peak]).size < 2
        or np.any((hit[:, c] > 0.68) & (np.abs(rel) > 0.176))
        or not np.any((rel < -0.007) & (rel > -0.22) & (phase[:, 0] > 0.53))
        or not np.any((rel > 0.016) & (rel < 0.25) & (phase[:, 2] > 0.54))
    ):
        return
    if hidden:
        if (
            abs(dt) > 0.091
            or np.max(glyph[:, :3]) > 0.41
            or np.any(text)
            or hit[:, 3].max() < 0.844
            or np.unique(t[peak & (hit[:, 3] > 0.74)]).size < 2
        ):
            return
        support = peak
    else:
        printed = glyph[:, 0] > 0.666
        valid = (rel > -0.075) & (rel < 0.213)
        if not np.any(fresh & (text | printed)) or np.any((text | printed) & (rel < -0.175)):
            return
        strong = (text & (strength > 0.89)) | (printed & (glyph[:, 0] > 0.855))
        support = (text | printed) & valid
        if not (
            np.any(valid & text & printed)
            or (hit[k, 0] > 0.88 and np.unique(t[support & strong]).size >= 2)
        ):
            return
    first = int(np.flatnonzero(peak)[0])
    if hidden or t[k] - t[first] > 0.045 or phase[first, 1] < 0.40:
        first = k
    proof = np.flatnonzero((support | peak) & (t >= t[first]))
    if np.unique(t[proof]).size < 2:
        return
    best = int(
        proof[0]
        if hidden
        else proof[(strength[proof] * (letters[proof] == 0) + glyph[proof, 0]).argmax()]
    )
    return dict(
        noteId=row['i'],
        grade='NORMAL',
        source='arrival',
        frame=best + 1,
        track=[int(n) + 1 for n in proof],
        onset=times[first],
        score=round(float(hit[:, c].max()), 5),
        slide_shape=row['slide']['shape'],
    )


def aligned_ribbon(row, times, span, trace, response, hidden, fps):
    """Resolve the end of a single rail using a second temporal crop reader."""
    model = trace.get('_ribbon')
    if (
        model is None
        or fps < 18
        or row['kind'] != 'SLIDE'
        or len(times) != 39
        or len(set(times)) < 23
        or row['slide'].get('stack_ids')
        or min(-span[0], span[1]) < 0.234
    ):
        return
    grade, onset, event, stage, word = model
    hit, phase, glyph = response
    letter = np.asarray(trace['letter'])
    conf = np.asarray(trace['confidence'])
    c = 3 if hidden else 0
    if grade[c] < 0.881:
        return
    t = np.asarray(times)
    k = int(onset.argmax())
    dt = t[k] - row['q']
    if not 2 <= k <= 34 or not max(-0.26, span[0] * 0.54) < dt < min(0.334, span[1] * 0.54):
        return
    rel = t - t[k]
    zone = abs(rel) < 0.071
    span0 = (rel >= -0.04) & (rel < 0.174)
    main = (event[:, c] > 0.71) & span0
    pulse = stage[:, 1] * event[:, c]
    if (
        onset[zone].sum() < 0.65
        or onset[k] < 0.21
        or max(pulse[zone]) < 0.56
        or np.unique(t[main]).size < 2
        or not np.any(main & zone)
        or not np.any((rel < -0.012) & (rel > -0.176) & (stage[:, 0] > 0.55))
        or not np.any((rel > 0.017) & (rel < 0.179) & (stage[:, 2] > 0.55))
    ):
        return
    # Conflicting banners can belong to another route, even when the
    # same slide shape reappears on a different key.
    alert = ((letter > 0) & (letter < 3) & (conf > 0.69)) | (glyph[:, 1:3].max(1) > 0.73)
    if (
        np.any(alert & (abs(rel) < 0.24))
        or np.max(hit[zone, 1:3]) > 0.40
        or np.max(word[span0, 1:3]) > 0.40
    ):
        return
    corroborated = hit[:, c] * phase[:, 1]
    if hidden:
        if (
            min(-span[0], span[1]) < 0.49
            or grade[c] < 0.953
            or np.any(alert)
            or np.any((letter < 3) & (conf > 0.83))
            or max(hit[:, 1:3].max(0)) > 0.406
            or max(hit[zone, c]) < 0.57
            or max(corroborated[zone]) < 0.285
            or max(pulse[zone]) < 0.735
            or not np.any((rel < -0.03) & (rel > -0.204) & (phase[:, 0] > 0.51))
            or not np.any((rel > 0.003) & (rel < 0.219) & (phase[:, 2] > 0.51))
        ):
            return
        valid = (main | ((hit[:, c] > 0.64) & span0)) & (rel >= -0.003)
        evidence = valid
    else:
        first = (letter == 0) & (conf > 0.745)
        second = glyph[:, 0] > 0.70
        third = word[:, 0] > 0.74
        read = (first & second) | (first & third) | (second & third)
        if not np.any(span0 & read & zone) or np.any((rel < -0.12) & (rel > -0.274) & read):
            return
        if max(corroborated[zone]) < 0.32 and not (
            np.any(span0 & first & second & third) and np.unique(t[span0 & read]).size >= 2
        ):
            return
        valid = (first | second | third) & span0 & (rel >= -0.003)
        evidence = valid & read
    ids = np.flatnonzero(valid)
    if np.unique(t[ids]).size < 2 or not np.any(evidence) or t[ids[0]] - t[k] > 0.07:
        return
    j = int(np.flatnonzero(evidence)[0])
    return dict(
        noteId=row['i'],
        source='arrival',
        grade='NORMAL',
        frame=j + 1,
        track=[int(h) + 1 for h in ids],
        onset=times[k],
        score=round(float(grade[c]), 5),
        slide_shape=row['slide']['shape'],
    )


def break_ribbon(row, times, span, trace, response, hidden, fps):
    """A visible JUST on a BREAK slide *tail* is critical. Never infer from yellow alone.

    Require the oriented, printed tail AND a separately timed arrival. Ordinary
    BREAK taps (including star heads) and hidden/stacked trails are ineligible.
    """
    slide = row.get('slide') or {}
    if (
        row['kind'] != 'BREAK'
        or not slide.get('route')
        or slide.get('stack_ids')
        or hidden
        or fps < 18
        or min(-span[0], span[1]) < 0.40
        or len(times) != 39
    ):
        return
    t = np.asarray(times)
    if not np.all(np.diff(t) >= 0) or np.unique(t).size < 23:
        return
    hit, phase, glyph = response
    raw = np.asarray(trace['letter'])
    confidence = np.asarray(trace['confidence'])
    dt = t - row['q']
    window = (dt > max(-0.32, span[0] * 0.52)) & (dt < min(0.46, span[1] * 0.52))
    positive = (raw == 0) & (confidence > 0.80) & (glyph[:, 0] > 0.71)
    mismatch = (
        (((raw == 1) | (raw == 2)) & (confidence > 0.61))
        | (glyph[:, 1:3].max(1) > 0.59)
        | (hit[:, 1:3].max(1) > 0.49)
    )
    if np.any(mismatch & window) or np.unique(t[window & positive]).size < 3:
        return
    joint = hit[:, 0] * phase[:, 1]
    k = int(np.argmax(joint * window))
    rel = t - t[k]
    if (
        joint[k] < 0.59
        or hit[k, 0] < 0.84
        or np.any((abs(rel) < 0.27) & mismatch)
        or np.any((rel < -0.115) & (rel > -0.37) & positive)
        or np.any((abs(rel) > 0.155) & window & (joint > 0.50))
    ):
        return
    if not (
        np.any((rel >= -0.17) & (rel < 0) & (phase[:, 0] > 0.59))
        and np.any((rel >= 0.01) & (rel <= 0.25) & (phase[:, 2] > 0.63))
    ):
        return
    run = np.flatnonzero(positive & (rel >= -0.067) & (rel < 0.245))
    if (
        np.unique(t[run]).size < 3
        or t[run[-1]] - t[run[0]] < 0.054
        or rel[run[0]] > 0.067
        or np.max(np.diff(t[run])) > 0.112
    ):
        return
    best = int(run[np.argmax(confidence[run] * glyph[run, 0])])
    onset = int(run[0])
    return dict(
        noteId=row['i'],
        grade='CRITICAL_PERFECT',
        frame=best + 1,
        score=round(float(min(confidence[best], glyph[best, 0], hit[k, 0])), 5),
        onset=times[onset],
        track=[int(z) + 1 for z in run],
        source='arrival',
        slide_shape=slide['shape'],
    )


def word_consensus(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Find repeated, matching text through a brief finger occlusion."""
    s = row['sequence_trace']
    aux = s.get('_strike')
    glyph = s.get('_glyph')
    if (
        row['kind'] == 'HOLD'
        or hidden
        or not aux
        or not pulse
        or not motion
        or not contact
        or glyph is None
        or min(-span[0], span[1]) < 0.074
    ):
        return
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0):
        return
    h, at, ev, phase, tag, speed = aux
    grade, pos, stage, arrow = pulse
    roll, move, body, turn, _ = motion
    local, hand, word, lamp, direction = contact
    br = row['kind'] == 'BREAK'
    n = 1 if br else 2
    panel = np.asarray(s.get('effect_votes', [0.0] * 6))
    primary = np.asarray(s['votes'])
    votes = np.array([h[0], grade[0], roll[:n].sum(), panel[0], primary[:n].sum()])
    if (
        np.count_nonzero(votes > 0.70) < 3
        or np.max(votes[:3]) < 0.82
        or (br and (max(grade[1], h[1], roll[2]) > 0.30 or tag[0] < 0.70))
        or max(h[1:5]) > 0.52
        or max(grade[1:5]) > 0.56
        or max(roll[2:6]) > 0.54
    ):
        return
    raw = np.asarray(s['letter'])
    power = np.asarray(s['confidence'])
    script = (raw < n) & (power > 0.68)
    broad = word[:, :n].sum(1) > 0.69
    fine = glyph[:, :n].sum(1) > 0.69
    visible = (script & broad) | (script & fine) | (broad & fine)
    yellow = lamp[:, 0] > 0.71
    colored = lamp[:, 1:3].max(1) > 0.66
    if rim:
        yellow |= rim[2][:, 0] > 0.7
        colored |= rim[2][:, 1:3].max(1) > 0.64
    bad = (
        ((raw >= n) & (raw < 5) & (power > 0.61))
        | (glyph[:, n:5].max(1) > 0.67)
        | (word[:, n:5].max(1) > 0.71)
    )
    prev, post = before.get('onset'), after.get('onset')
    dt = t - row['q']
    zone = (dt > -0.105) & (dt < 0.163) & (dt > span[0] + 0.014) & (dt < span[1] + 0.018)
    zone &= t > prev + 0.046 if prev is not None else dt > span[0] * 0.55
    zone &= t < post - 0.04 if post is not None else dt < span[1] * 0.67
    if not np.any(zone):
        return
    stamp = set(before.get('used', ())) | set(after.get('used', ()))
    used = np.asarray([x in stamp for x in t])
    active = (
        0.4 * ev[:, 0] * phase[:, 1]
        + 0.3 * move[:, :n].sum(1) * body[:, 1]
        + 0.3 * local[:, :n].sum(1) * hand[:, 1]
    )
    delta = t[None, :] - t[:, None]
    near = abs(delta) < 0.046
    later = (delta >= -0.002) & (delta < 0.086)
    prompt = near @ pos
    start = near @ at
    show = (later @ (visible & ~used).astype(float)).clip(0, 2)
    renewal = visible & ~np.r_[False, visible[:-1]]
    score = (
        (0.39 * at + 0.36 * pos + 0.43 * active + 0.12 * renewal + 0.08 * visible)
        * (0.34 + 0.35 * prompt + 0.31 * start)
        * (0.47 + 0.49 * show)
    )
    k = int((score * zone).argmax())
    rel = t - t[k]
    front = (rel >= -0.028) & (rel < 0.06)
    band = (rel >= -0.002) & (rel < 0.15)
    if post is not None:
        band &= t < post - 0.005
    if (
        score[k] < 0.085
        or max(prompt[k], start[k]) < 0.28
        or np.any(front & (bad | colored))
        or np.any(band & bad)
        or not np.any(band & visible)
        or np.max(active[front]) < 0.061
        and (max(prompt[k], start[k]) < 0.62 or not np.any(front & visible))
    ):
        return
    if br and (
        votes[4] < 0.82
        or not np.any(band & script & fine)
        or np.any(band & (direction[:, 1:].max(1) > 0.56))
    ):
        return
    if len(np.flatnonzero((bad | colored) & (abs(dt) < 0.134))) or not -0.068 < dt[k] < 0.122:
        return
    if used[k] and (max(active[front]) < 0.19 or max(pos[k], at[k]) < 0.29):
        return
    good = band & visible
    if np.unique(t[good & ~used]).size < 2:
        return
    if not np.any(good & front) or not np.any(good & yellow):
        return
    ids = np.flatnonzero(good & ~used)
    return dict(
        noteId=row['i'],
        source='contact',
        grade='NORMAL',
        frame=int(ids[0]) + 1,
        track=[int(z) + 1 for z in ids],
        onset=row['sample_times'][k],
        score=round(float(np.sort(votes)[2]), 5),
    )


def cross_check(row, span, pulse, motion, contact, rim, hidden, before, after):
    """Use independently localized print and onset evidence across short occlusions."""
    s = row['sequence_trace']
    glyph = s.get('_glyph')
    if not s.get('_strike') or not pulse or not motion or not contact or glyph is None:
        return
    head, a1, surge, p1, _, _ = s['_strike']
    result, a2, _, _ = pulse
    overall, wave, p2, _, _ = motion
    letter, p3, word, flash, clock = contact
    t = np.asarray(row['sample_times'])
    if len(t) != 13 or np.unique(t).size < 7 or np.any(np.diff(t) < 0):
        return
    primary = np.asarray(s['votes'])
    br = row['kind'] == 'BREAK'

    def folded(a):
        z = a[..., :5].copy()
        if not br:
            z[..., 0] += z[..., 1]
            z[..., 1] = 0.0
        return z

    elected = np.array(
        [
            folded(head),
            folded(result),
            folded(np.r_[overall[0] + overall[1], overall[2:]]),
            folded(primary),
            folded(np.asarray(s.get('effect_votes', [0.0] * 6))),
        ]
    )
    raw = folded(np.eye(6)[s['letter']] * np.asarray(s['confidence'])[:, None])
    printed = folded(word)
    detail = folded(glyph)
    c = int(np.argmax(elected.sum(0)))
    votes = elected[:, c]
    grade = ('NORMAL', 'PERFECT', 'GREAT', 'GOOD', 'MISS')[c]
    if c not in (2, 3, 4) or hidden or min(-span[0], span[1]) < 0.113:
        return
    # An unresolved neighbour can own the same physical ribbon. Reject
    # a residual word when its onset could be attributed to either hit.
    if (before.get('grade') == 'UNCERTAIN' and -span[0] < 0.18) or (
        after.get('grade') == 'UNCERTAIN' and span[1] < 0.18
    ):
        return
    track0 = folded(surge)[:, c] * p1[:, 1]
    track1 = (wave[:, c + 1] if c else wave[:, :2].sum(1)) * p2[:, 1]
    track2 = folded(letter)[:, c] * p3[:, 1]
    physical = np.stack((track0, track1, track2))
    lamps = flash[:, :4].copy()
    if rim:
        lamps = np.maximum(rim[2], lamps)
    light = lamps[:, max(0, c - 1)] if c != 4 else np.zeros(13)
    ink = np.array([raw[:, c], printed[:, c], detail[:, c]])
    visible = ink.max(0)
    active = physical.mean(0)
    score = 0.61 * active + 0.33 * (a1 + a2) + 0.12 * visible
    prev, post = before.get('onset'), after.get('onset')
    dt = t - row['q']
    zone = (dt > -0.148) & (dt < 0.18) if c != 4 else (dt > 0.087) & (dt < 0.326)
    zone &= t > prev + 0.05 if prev is not None else dt > span[0] * 0.63
    zone &= t < post - 0.052 if post is not None else dt < span[1] * 0.83
    if not np.any(zone):
        return
    k = int(np.argmax(zone * score))
    rel = t - t[k]
    early = (rel < -0.01) & (rel > -0.123)
    front = abs(rel) < 0.045
    band = (rel >= -0.002) & (rel < 0.157)
    if post is not None:
        band &= t < post - 0.002
    if prev is not None:
        front &= t > prev + 0.02
    stamps = set(before.get('used', ())) | set(after.get('used', ()))
    used = np.array([v in stamps for v in t])
    side = np.max(np.stack([np.delete(arr, c, axis=1) for arr in [printed, detail, raw]]), axis=(0, 2))
    prompt = np.array([a1[front].sum(), a2[front].sum()])
    power = physical[:, front].max(1)
    guide = clock[:, 1:].max(1)
    if not zone[k] or used[k] or not np.any(front) or not np.any(band) or score[k] < 0.15:
        return
    if (
        np.count_nonzero(votes > 0.64) < 3
        or max(votes[:3]) < 0.83
        or max(power) < 0.36
        or max(prompt) < 0.25
    ):
        return
    if c != 4 and not np.any(band & (light > 0.63)) and np.max(ink[:, band].min(0)) < 0.79:
        return
    if c == 4 and not np.any(band & (visible > 0.83)):
        return
    seen = (visible > 0.70) & (((ink > 0.55).sum(0) >= 2) | ((light > 0.86) & (guide > 0.74)))
    if c == 4:
        seen = (ink[1] > 0.70) & (visible > 0.75)
    if c != 4 and max(power) > 0.78 and votes[4] > 0.9:
        seen |= (light > 0.84) & (guide > 0.76) & (visible > 0.42)
    if np.any(early & (visible > 0.77)) and power.max() < 0.75:
        return
    if not np.any(seen & front & band):
        return
    if np.any((side > 0.83) & front & band) and max(power) < 0.8:
        return
    if before.get('grade') == grade and dt[k] < -0.032:
        return
    if prev is not None and t[k] - prev < 0.087:
        return
    if post is not None and post - t[k] < 0.072:
        return
    if before.get('grade') == grade and t[k] - before.get('onset', t[k]) < 0.112:
        return
    if c != 4 and abs(dt[k]) > 0.107:
        return
    proof = band & seen & ~used
    if np.unique(t[proof]).size < 2 or not np.any(front & proof):
        return
    ids = np.flatnonzero(proof)
    return dict(
        noteId=row['i'],
        grade=grade,
        source='contact',
        frame=int(ids[0]) + 1,
        track=[int(z) + 1 for z in ids],
        onset=row['sample_times'][k],
        score=round(float(np.sort(votes)[-3]), 5),
    )


def touch_word(row, stamps, span, trace, response, hidden, fps):
    """A visible TOUCH word must appear on a fresh effect at the same pad."""
    if (
        hidden
        or row['kind'] != 'TOUCH'
        or len(stamps) != 13
        or fps < 18
        or trace.get('touch_conflict')
        or min(-span[0], span[1]) < 0.197
    ):
        return
    t = np.asarray(stamps)
    if np.unique(t).size < 8 or np.any(np.diff(t) < 0):
        return
    hit, phase, meaning = response
    votes = np.asarray(trace['votes'])
    name = np.asarray(trace['letter'])
    prob = np.asarray(trace['confidence'])
    if (
        votes[0] < 0.90
        or np.max(hit[:, 2]) > 0.28
        or np.max(meaning[:, 3]) > 0.52
        or np.any((name > 1) & (name < 5) & (prob > 0.69))
    ):
        return
    text = (name == 0) & (prob > 0.66)
    tag = meaning[:, 2] > 0.64
    visible = text | tag
    start = hit[:, 1] * phase[:, 1]
    support = hit[:, 1] > 0.65
    if np.unique(t[visible]).size < 2 or not (np.any(text) or np.any(support & tag)):
        return
    onset = start + 0.24 * hit[:, 1] + 0.2 * text + 0.13 * tag
    dt = t - row['q']
    eligible = (dt > -0.079) & (dt < 0.24) & (np.arange(len(t)) >= 1) & (np.arange(len(t)) <= 10)
    eligible &= np.any(
        ((t[:, None] - t[None, :] > 0.006) & (t[:, None] - t[None, :] < 0.164))
        & ((phase[:, 0] > 0.52) | (meaning[:, 0] > 0.64))[None, :],
        axis=1,
    )
    if not np.any(eligible):
        return
    k = int((onset * eligible).argmax())
    rel = t - t[k]
    near = (rel >= -0.003) & (rel < 0.133)
    end = (rel > 0.018) & (rel < 0.216)
    front = abs(rel) < 0.072
    agree = visible & (support | ((hit[:, 1] > 0.33) & text))
    if not -0.046 < dt[k] < 0.137 or np.any(text & (rel < -0.054)):
        return
    if (
        not np.any(end & (phase[:, 2] > 0.41))
        or not np.any(agree & front)
        or max(start[front]) < 0.4
        or not np.any(front & (text | tag) & (phase[:, 1] > 0.36))
    ):
        return
    if not np.any(text & front) and (
        np.unique(t[support & front]).size < 2 or np.unique(t[visible & front]).size < 2
    ):
        return
    words = np.flatnonzero(near & (visible | support))
    if np.unique(t[words]).size < 2 or t[words[0]] - t[k] > 0.04:
        return
    return dict(
        noteId=row['i'],
        grade='NORMAL',
        source='bloom',
        onset=stamps[k],
        frame=int(words[0]) + 1,
        score=round(float(votes[0]), 5),
        track=[int(n) + 1 for n in words],
    )
