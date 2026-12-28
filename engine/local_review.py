"""Shortlist local DX score changes. Never infer a grade from a score."""
from fractions import Fraction
import core,neural,calibrate,model_review as mr,detector,score_review as audit

def candidate(r,hits,fps):
    # A single word must be absent in F1 and appear at the expected lane in
    # both later frames. A lingering, hidden, mixed or low-score label defers.
    if r.get('nearby') or r.get('rivals') or 'slide' in r or r['kind'] not in ('TAP','HOLD','BREAK'):return
    if len(hits)!=2 or {z['frame'] for z in hits}!={2,3}:return
    if not all(z['score']>=.92 and z.get('ocr')==z['grade'] and z.get('ocr_score',0)>=.90 for z in hits):return
    vote=neural.decide(r,hits,fps)
    if not calibrate.loss(r['kind'],vote['grade']):return
    if detector.overlap(hits[0]['box'],hits[1]['box'])<.60:return
    return vote

def windows(j):
    # Only localize observed changes with stable plateaus on both sides.
    trace=j['local_trace']
    timeline=[]
    for a,b in zip(trace,trace[1:]):
        if not (a['value']>b['value'] and 0<b['t']-a['until']<=.15):continue
        if a['until']-a['t']<.06 or b['until']-b['t']<.06:continue
        timeline.append((a['until']-.17,b['t']+.05,(a['value']-b['value'])/10000))
    return timeline

def screen(j):
    """Run the deployed recognizers just on local loss windows. Candidates that
    do not pass *all* controls are sent to the normal bounded visual review."""
    if not j.get('engine') or j.get('mode')!='auto' or not j.get('scan') or j.get('source_folder'):return
    if j['mode_name'] not in ('practice','analyzeByAI','resume') or j.get('requested') or j.get('judge_display')=='fast_late':return
    ranges=windows(j)
    if not ranges:return
    try:fps=float(Fraction(j['m'].get('fps') or '0'))
    except (ValueError,ZeroDivisionError):return
    if fps<15:return
    by_id={r['i']:r for r in j['rows']}
    buckets=[];selected=set()
    for lo,hi,drop in ranges:
        rows=[r for r in j['rows'] if lo<=r['q']<=hi]
        buckets.append((rows,drop))
        selected.update(r['i'] for r in rows if 'slide' not in r)
    rows=[r for r in j['rows'] if r['i'] in selected]
    # Do not let a noisy score region turn the fast path into a full read.
    if not rows or len(rows)>384:return
    candidates={}
    for pos in range(0,len(rows),32):
        if mr.stopped(j):raise ValueError('NS_TASK_STOPPED')
        batch=rows[pos:pos+32]
        try:imgs=mr.frames(j['m'],j['area'],batch)
        except (OSError,ValueError) as exc:
            j['warning']='本地预筛解码失败，保留局部视觉复核。'+str(exc)[:120]
            return
        detector.observe(j,imgs)
        if not j.get('engine'):return
        for r in batch:
            i=r['i']
            hit=candidate(r,j['signals'].get(i,()),fps)
            if hit:candidates[i]=hit
    j['screened']=len(rows)
    # Training labels are always adjudicated explicitly. Machine results
    # can never create training data or verify themselves in practice.
    if j.get('training') or j['mode_name'] not in ('resume','analyzeByAI'):return
    info=core.summary(j['project'])
    for rows,drop in buckets:
        if len(rows)!=1:continue
        r=rows[0];i=r['i']
        if i not in candidates or i in j['marks'] or r['kind']=='BREAK':continue
        if sum(lo<=r['q']<=hi for lo,hi,_ in ranges)!=1:continue
        v=candidates[i]
        cost=core.cost(info,r['kind'],v['grade'])
        if not cost or not cost[0]-audit.EPS<=drop<=cost[1]+audit.EPS:continue
        # The grade came from both local readings. The observed drop only
        # vetoes an inconsistent judgement, and never selects a grade.
        marks,un=mr.record(dict(marks=j['marks']),by_id,[v],[],conflicts={})
        if un:continue
        marks[i]['event'].update(origin='local_onnx_ocr',confidence=v['score'],memo='本地 ONNX 与 OCR 双帧一致，分数交叉核对')
        j['marks'].update(marks)
        j['first'][i]=dict(v,origin='local_onnx_ocr')
        j['why'][i]=['本地 ONNX 和 OCR 一致，未经会话复核']

def count(j):
    return sum(v['event'].get('origin')=='local_onnx_ocr' for v in j['marks'].values())
