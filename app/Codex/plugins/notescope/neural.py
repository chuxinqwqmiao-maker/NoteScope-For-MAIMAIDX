"""Local inference, event construction and evidence summaries."""
from collections import Counter
import slide_review
from fractions import Fraction
from pathlib import Path
import csv, hashlib, json
from PIL import Image
import detector, sight, calibrate

THRESHOLD=.80
METHOD='onnx_only'

def tail_status():
    """Identify the local fix separately from the installed weight version."""
    return dict(revision=1,opencv=slide_review._cv() is not None,
                methods=['too_late','printed_grade','center_strip'],dual_view=True)

def load(x):
    filename=Path(x['judge_model']).expanduser() if x.get('judge_model') else detector.default_path()
    try:
        if not filename.is_file():raise ValueError('缺少基础模型。请先用同版完整公开包启用 models 目录，再重启客户端。无需自行训练。')
        net=detector.Detector(filename,ocr=False)
        if not net.named:raise ValueError('缺少五类判定 names 元数据，请使用训练脚本导出的权重。')
        import sequence_review
        try:
            sequence_review.attach(net, filename)
        except ValueError as exc:
            raise ValueError(str(exc)[:200]+' 使用公开版时请完整恢复 models 目录，'
                             '保留 judge.bundle.json 与所有同批权重，再检查模型路径。') from exc
        return net
    except ImportError as exc:
        raise sight.Reject('NS_MODEL_UNAVAILABLE','当前 Python 缺少可用的 ONNX Runtime。请安装 onnxruntime。') from exc
    except Exception as exc:
        raise sight.Reject('NS_MODEL_UNAVAILABLE',str(exc)[:380]) from exc

def predict(net,im):
    try:return net.predict(im)
    except Exception as exc:
        raise sight.Reject('NS_INFERENCE_FAILED','神经网络推理失败，整次测试已停止。'+str(exc)[:260]) from exc

def model_profile(net, probe=False):
    """Compare the networks actually loaded by the reader, not just filenames.

    The public bundle ID is computed from the 14 name/digest pairs, omitting
    manifest formatting and model location. Custom deployments remain valid.
    """
    import r61_review, r8_review, r16_review, sequence_review
    temporal = getattr(net,'temporal_info',None) or {}
    hashes = {'judge': net.model_id}
    hashes.update({name: entry.get('sha256') for name,entry in temporal.items()
                   if isinstance(entry,dict)})
    missing = sorted(set(sequence_review.SHAPES)-set(hashes))
    fingerprint = hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    exact = fingerprint == '8de5ca5a5cff95e60aed7482eff4a9654b079a8dffb0108ad4cf470e4ebe7fc4'
    status = ('与公开版 14 个基础网络一致。' if exact else
              '未加载全部基础网络。使用公开版时请启用整套 models，保留 judge.bundle.json 和所有同批权重。'
              if missing else '基础网络与公开版版本不同，可能使用了自定义模型。')
    return dict(loaded=len(hashes),expected=1+len(sequence_review.SHAPES),
                matches_public=exact,missing=missing,summary=status,
                r8=r8_review.status(probe=probe),r8_use='基础网络匹配公开版时，自动复查待核按键。',
                r16=r16_review.status(probe=probe),r16_use='复查延迟 TOUCH MISS、粉绿反馈归属及星尾独立判定条和到达。颜色、快慢或轨迹均不能单独定级。',
                r61=r61_review.status(),r61_use='仅提供待核建议，不参与认歌、查谱或基础判定。')


def ready(x):
    net=load(x)
    predict(net,Image.new('RGB',(180,140)))
    profile=model_profile(net, probe=True)
    return dict(ready=True,model_id=net.model_id,method=METHOD,model_profile=profile,
                temporal_models=getattr(net,'temporal_info',None),side=net.side,provider=getattr(net,'provider',None),
                provider_warning=getattr(net,'provider_warning',None),
                message=profile['summary']+'模型可运行。自检不衡量识别准确率。请核实布局、谱面和校时，调用 notescope_test。')

def pending(i,reason):
    return dict(noteId=i,grade='UNCERTAIN',reason=reason)

def decide(r,hits,fps):
    i=r['i']
    if not hits:return pending(i,'未检出判定字')
    if any(v.get('ambiguous') for v in hits):return pending(i,'检测类别冲突')
    if len({v['grade'] for v in hits})>1:return pending(i,'帧间判定冲突')
    if len({v['frame'] for v in hits})!=len(hits):return pending(i,'同帧多处判定')
    good=[]
    for v in hits:
        k=v['frame']
        t=r['times'][k-1]
        if v['score']<THRESHOLD or t<=r['q']:continue
        x,y,X,Y=v['box']
        if x<=0 or y<=0 or X>=180 or Y>=140:continue
        if abs((x+X)/2-90)>42 or abs((y+Y)/2-70)>35:continue
        good.append(v)
    if len(good)!=2:return pending(i,'判定后有效帧不足或置信度低')
    a,b=good
    if fps<=0 or abs(r['times'][2]-r['times'][1])<max(.05,1/fps):
        return pending(i,'片段边界或帧率不足')
    if detector.overlap(a['box'],b['box'])<.35:return pending(i,'两帧判定位置不一致')
    best=max(good,key=lambda v:v['score'])
    return dict(noteId=i,grade=best['grade'],frame=best['frame'],score=best['score'],box=best['box'],
                onset=min(r['times'][v['frame']-1] for v in good),source='detector',
                detector_times=[r['times'][v['frame']-1] for v in good])

def delayed_miss(r,hits,fps):
    """Only a coherent, unambiguous late text track can recover a missed label."""
    i=r['i']
    if fps<=0 or not hits:return None
    if r.get('nearby') or r.get('rivals'):return None
    if any(v['grade']!='MISS' or v.get('ambiguous') for v in hits):return None
    if len({v['frame'] for v in hits})!=len(hits):return None
    times=r['late_times']
    good=[]
    for v in hits:
        if v['score']<THRESHOLD:continue
        x,y,X,Y=v['box']
        # The camera may displace a complete MISS towards either edge.
        if x<=0 or y<=0 or X>=180 or Y>=140:continue
        if abs((x+X)/2-90)>66 or abs((y+Y)/2-70)>39:continue
        good.append(v)
    if len(good)<2:return None
    # Keep one text track. Exclude duplicate instants and clipped low-FPS tails.
    if any(detector.overlap(a['box'],b['box'])<.35 for a,b in zip(good,good[1:])):return None
    stamps=[times[v['frame']-4] for v in good]
    if max(stamps)-min(stamps)+1e-6<max(.05,1/fps):return None
    best=max(good,key=lambda v:v['score'])
    return dict(noteId=i,grade='MISS',frame=best['frame'],score=best['score'],box=best['box'],late_miss=True,onset=min(stamps),source='delayed',detector_times=stamps)

def evidence_times(r):
    if 'sample_times' in r:return r['sample_times']
    return r['times']+r.get('late_times',[])

def resolve_stacks(j,fps):
    # Identical crops from the same lane are not independent observations.
    # Require as many distinct, stable ONNX tracks as there are chart tails.
    # Different grades cannot be assigned to different routes without vision.
    lookup={r['i']:r for r in j['rows']}
    for r in j['rows']:
        ids=r.get('slide',{}).get('stack_ids',())
        if not ids or r['i']!=ids[0] or not all(i in lookup for i in ids):continue
        reason='叠星须分别确认，不能把同一检测复制到多条滑尾'
        for i in ids:j['final'][i]=pending(i,reason)
        hits=j['signals'][r['i']]
        if len(hits)!=2*len(ids) or any(v.get('ambiguous') or v['score']<THRESHOLD for v in hits):continue
        if len({v['grade'] for v in hits})!=1:continue
        tracks=[[v for v in hits if v['frame']==k] for k in (2,3)]
        if any(len(group)!=len(ids) or any(detector.overlap(a['box'],b['box'])>.10
                for n,a in enumerate(group) for b in group[:n]) for group in tracks):continue
        pairs=[]
        for a in tracks[0]:
            matches=[b for b in tracks[1] if detector.overlap(a['box'],b['box'])>=.50]
            if len(matches)==1:pairs.append((a,matches[0]))
        if len({id(b) for a,b in pairs})!=len(ids):continue
        votes=[decide(lookup[i],pair,fps) for i,pair in zip(ids,pairs)]
        if any(v['grade']=='UNCERTAIN' for v in votes):continue
        for v in votes:j['final'][v['noteId']]=dict(v,stacked=True)

def _single_detector(j,net,mr,fps,rows):
    for pos in range(0,len(rows),48):
        if mr.stopped(j):raise ValueError('NS_TASK_STOPPED · ONNX 已取消，未提交不完整测试。')
        batch=rows[pos:pos+48]
        imgs=mr.frames(j['m'],j['area'],batch)
        unresolved=[]
        for r in batch:
            i=r['i']
            hits=[dict(item,frame=k+1) for k in range(3) for item in predict(net,imgs[i,k])]
            j['signals'][i]=hits
            v=decide(r,hits,fps)
            # A pre-existing MISS or same-lane overlap cannot be attributed safely.
            delayed_ok=not r.get('nearby') and not r.get('rivals') and all(
                h['grade']=='MISS' and not h.get('ambiguous') and r['times'][h['frame']-1]>r['q'] for h in hits)
            if v['grade']=='MISS' and not delayed_ok:
                v=pending(i,'MISS 可能来自邻近音符或上一颗残留')
            elif mr.ambiguous(r,v):
                v=pending(i,'同键 TAP 与 BREAK 的判定帧归属不清')
            j['final'][i]=v
            if (delayed_ok and v['grade']=='UNCERTAIN' and fps>0 and
                j['window'][1]-r['q']>=.24):
                unresolved.append(r)
        if not unresolved:continue
        times,late=mr.late_frames(j['m'],j['area'],unresolved,j['window'])
        for r in unresolved:
            i=r['i']
            r['late_times']=times.get(i,[])
            extra=[dict(item,frame=k+4) for k in range(len(r['late_times'])) for item in predict(net,late[i,k])]
            j['signals'][i].extend(extra)
            v=delayed_miss(r,extra,fps)
            if v:j['final'][i]=v
            elif any(h['grade']=='MISS' for h in extra):
                j['final'][i]=pending(i,'延迟 MISS 证据不足或冲突')
    resolve_stacks(j,fps)

def _evaluate(j,x,net,mr,fps):
    """Run one view through all temporal, overlap and contact checks."""
    rows=j['rows']
    j.update(model_id=net.model_id,provider=getattr(net,'provider',None),signals={},final={},closed=False,training=False)
    if getattr(net,'temporal',None):
        import sequence_review
        mr.locate_letters(j,x,net)
        sequence_review.analyze(j,net,mr,fps,predict,delayed_miss)
        if j.get('letter_layout'):
            j.setdefault('sampling',{})['letter_layout']=j['letter_layout']
    else:
        _single_detector(j,net,mr,fps,rows)
    # Neighboring notes can share a lingering judgement, even across batches.
    recent={}
    by_id={r['i']:r for r in rows}
    duplicates=set()
    for r in rows:
        i=r['i']
        v=j['final'][i]
        if v['grade']=='UNCERTAIN':continue
        stamp=evidence_times(r)[v['frame']-1]
        key=(tuple(r['rect']),v['grade'],bool('slide' in r) if j.get('temporal_models') else False)
        prev=recent.get(key)
        if prev and (round(r['q']-prev[1], 9)<.13 or sight.duplicate_time(stamp, prev[2])):
            a=j['final'][prev[0]]
            separate=(j.get('temporal_models') and sequence_review.distinct_repeats(r,v,by_id[prev[0]],a))
            if not separate and not slide_review.confirmed_pair(r,v,prev[0],a):
                duplicates.update((i,prev[0]))
        recent[key]=(i,r['q'],stamp)
    for i in duplicates:j['final'][i]=pending(i,'同位置连打可能重复')
    if j.get('temporal_models'):
        sequence_review._apply_impact(j,fps)
        sequence_review.guard_key_words(j,fps)
        for row in rows:
            # Make this a first-pass uncertainty before queueing R8 or AI.
            i=row['i']
            if (j['final'][i]['grade']=='MISS' and 'slide' not in row
                    and row.get('sequence_trace',{}).get('flat_before_key')):
                j['final'][i]=pending(i,'判定前按键区域无可辨认的画面，需复核 MISS 字样')
    if j.get('sampling',{}).get('word_probes'):
        j['sampling']['word_confirmed']=sum(v.get('source')=='word_track' for v in j['final'].values())

def guard_clipped(job,view):
    """A reconstructed screen has geometry outside the video, never grade evidence there."""
    fit=(view or {}).get('marker_fit') or {}
    if fit.get('method')=='oblique_dots':
        job.setdefault('sampling',{})['marker_fit']=dict(fit)
    left=(view or {}).get('left_view') or {}
    if left.get('fit') in ('arcs','guided_arcs'):
        fields=('fit','center','radii','inner','outer','ratio','votes','residual','clipped',
                'calibration','markers','marker_error_px','outer_visible')
        job.setdefault('sampling',{})['button_rim']={key:left[key] for key in fields if key in left}
    if not left.get('clipped') or not view.get('quad') or view.get('capture'):
        return
    import button_rim as rim
    import numpy as np
    rows=job['rows']
    projection=rim.cv2.getPerspectiveTransform(rim.CORNERS,np.float32(view['quad']).reshape(4,2))
    centers=np.float32([[row['u'],row['v']] for row in rows])
    positions=rim.project(projection,centers*2-1)
    count=0
    for row,xy in zip(rows,positions):
        if np.all((xy>=0)&(xy<1)):
            continue
        row['outside_frame']=True
        i=row['i']
        job['final'][i]=pending(i,'判定中心在原片画面外，无可靠等级证据')
        count+=1
    job.setdefault('sampling',{})['outside_frame']=count


def run(j,x,*,project=None,view=None):
    import model_review as mr
    net=load(x)
    try:fps=float(Fraction(j['m'].get('fps') or '0'))
    except (ValueError,ZeroDivisionError):fps=0
    reader = profile = None
    if j.get('mode_name')=='test' and getattr(net,'temporal',None):
        import r16_review
        profile=model_profile(net)
        reader=r16_review.start(j,x,profile,fps)
        if reader.info['state']=='ready':
            j['_r16']=reader
    try:
        _evaluate(j,x,net,mr,fps)
    finally:
        j.pop('_r16',None)
    if j.get('scene')=='dual' and j.get('temporal_models'):
        import dual_review
        dual_review.recover(j,project,view,x,net,mr,_evaluate,fps)
    guard_clipped(j,view)
    if j.get('mode_name')=='test' and j.get('temporal_models'):
        import r8_review
        r8_review.review(j,project,view,x,profile or model_profile(net),mr.stopped)
        if reader is not None:
            reader.finish(j)
    rows=j['rows']
    for r in rows:record(j,r)
    guard_contact_overlap(j)
    j.update(at=len(rows),closed=True)
    return response(j)

def record(j,r):
    i=r['i']
    v=j['final'][i]
    if v['grade']=='UNCERTAIN':j['pending'].add(i)
    elif calibrate.row_loss(r,v['grade']):
        e=dict(noteId=i,grade=v['grade'],observed=v['grade'],basis='judge',t=v.get('evidence_time',evidence_times(r)[v['frame']-1]),
               memo='ONNX 延迟 MISS 复核' if v.get('late_miss') else 'ONNX 独立测试')
        # Printed grades are rule-based evidence. Never label a template
        # correlation as a network probability or create a training box.
        if v.get('strip_method') not in ('too_late','printed_grade') and v.get('source')!='ai_pending':
            e['confidence']=v['score']
        if 'onset' in v:
            e.update(t=v['onset'],feedback_time=v['onset'],evidence_time=e['t'],chart_time=r['q'])
            if v.get('source') not in ('delayed','detector'):e.update(memo='ONNX 滑尾判定条' if 'slide' in r else 'ONNX 连续帧复核')
        if v.get('source')=='pad_word':e.update(memo='TOUCH 延迟判定字 · 双取景多帧核对')
        if v.get('source')=='r8_g11':
            e.update(memo='ONNX R8 G11 多帧补判')
        if v.get('source')=='feedback':
            e.update(effect=v['effect'],memo='ONNX 判定线和按键灯')
        if v.get('strip_method')=='printed_grade':
            e['memo']='滑尾 · 快慢条附带等级'
        elif v.get('strip_method')=='center_strip':
            e['memo']='滑尾 · 快慢字与判定条模型复查'
        if v.get('direction') in ('FAST','LATE'):
            e['direction']=v['direction']
        if v.get('strip_method'):
            e['strip_method']=v['strip_method']
        if v.get('view')=='handcam':
            e.update(evidence_view='handcam',memo='ONNX 实体手元复查 · '+e['memo'])
        slide_review.decorate(e,r,v)
        if v.get('source')=='ai_pending':
            e.update(origin='ai_pending',memo='AI 关键帧复核'+(' · TOO LATE' if v.get('slide_text')=='TOO LATE' else ''))
        if v.get('source')=='r8_g11':e['origin']='r8_g11'
        if v.get('source') in ('optical_tail','optical_pink','optical_green'):
            e.update(origin=v['source'],memo=decision_source(v))
            if v['source']=='optical_pink':e['effect']='pink'
            if v['source']=='optical_green':e['effect']='green'
        if v.get('source')=='r16_late':e.update(origin='r16_late',memo='R16 TOUCH 延迟 MISS · 双网络多帧核对')
        j['marks'][i]=dict(event=e,rect=r['rect'],rotation=r['a'])


def guard_contact_overlap(j):
    """A late contact supplement must not re-use a sequence flash.

    Impact proposals can precede an already settled sequence, so looking
    only at earlier neighbours misses this case. Compare final onsets, not
    chart times or the independently selected clearest frames. Neither
    contact nor sequence supplies the verified restart of a native pair.
    """
    if j.get('mode_name')!='test' or not j.get('marks'):
        return
    sequences = {}
    contacts = []
    for row in j['rows']:
        i = row['i']
        v = j['final'].get(i, {})
        if (i not in j['marks'] or 'slide' in row or 'onset' not in v or
                row.get('label') not in tuple('12345678') or
                v.get('source') not in ('sequence','contact')):
            continue
        key = (row['label'], tuple(row['rect']), v['grade'])
        if v['source']=='sequence':
            sequences.setdefault(key, []).append((row,v))
        else:
            contacts.append((key,row,v))
    for key,row,v in contacts:
        for other,prior in sequences.get(key, ()):
            if not sight.duplicate_time(v['onset'], prior['onset']):
                continue
            if (v.get('direction') and prior.get('direction') and
                    v['direction']!=prior['direction']):
                continue
            # Never discard a stale or inconsistent checkpoint mark to
            # make an export succeed. Require both original records.
            expected = dict(final=j['final'], pending=set(), marks={})
            record(expected,row)
            record(expected,other)
            i, k = row['i'], other['i']
            if any(expected['marks'].get(n)!=j['marks'][n] or n in j['pending']
                   for n in (i,k)):
                continue
            j['final'][i] = pending(i,'同键补判与连续帧判定过近，缺少独立击打证据')
            j['pending'].add(i)
            del j['marks'][i]
            break


def response(j):
    response=summary(j)
    response['pending_count']=len(j['pending'])
    notice='覆盖率不是准确率，待核未计分。用相同参数和 review_id 预览、导出。'
    if response['low_coverage']:
        notice='至少一半音符待核，无法可靠估算达成率。请说明已识别数和主要待核原因，不能把未检出掉分解释为全准。'+notice
    if len(j['pending'])>16:
        response['uncertain']=response['uncertain'][:16]
        response['uncertain_truncated']=True
    return dict(**response,state='done',marks=len(j['marks']),notice=notice),None

def summary(j):
    total=len(j['rows'])
    recognized=total-len(j['pending'])
    methods=Counter(v['strip_method'] for v in j['final'].values() if v.get('strip_method'))
    import pending_review
    ai=pending_review.summary(j)
    return dict(method='onnx_plus_ai' if ai and ai['applied'] else METHOD,ai_review=ai,mode='test',provider=j.get('provider'),temporal_models=j.get('temporal_models'),sampling=j.get('sampling'),review_id=j['id'],model_id=j['model_id'],reviewed=total,
                recognized=recognized,total=total,coverage=round(recognized/total,5),window=j['window'],
                low_coverage=recognized*2<=total,
                grades=dict(Counter(v['grade'] for v in j['final'].values())),uncertain=sorted(j['pending']),
                tail_recovered=dict(methods),r8=(j.get('sampling') or {}).get('r8'),
                r16=(j.get('sampling') or {}).get('r16'),
                reasons=dict(Counter(j['final'][i]['reason'] for i in j['pending'])))

def save(j,p,folder):
    report=dict(schema='NoteScope/Inference-1',**summary(j),source=p['source_stamp'],area=j['area'],
                min_score=THRESHOLD,ocr=False,visual_review=bool(j.get("pending_review",{}).get("cursor")),rows=[])
    omitted={i:reason for reason,ids in j.get('pending_review',{}).get('omitted',{}).items() for i in ids}
    for r in j['rows']:
        i=r['i']
        report['rows'].append(dict(noteId=i,kind=r['kind'],position=r['label'],q=r['q'],times=evidence_times(r),
                                   rect=r['rect'],rotation=r['a'],detections=j['signals'][i],decision=j['final'][i],
                                   **({'ai_review':r['ai_review']} if 'ai_review' in r else {}),
                                   **({'ai_not_sent':omitted[i]} if i in omitted else {}),
                                   **({'r16':r['r16_review']} if 'r16_review' in r else {}),
                                   **({'r16_panel':r['r16_panel']} if 'r16_panel' in r else {}),
                                   **({'r8':r['r8_review']} if 'r8_review' in r else {}),
                                   **({'sequence':r['sequence_trace']} if 'sequence_trace' in r else {}),
                                   **({'slide':r['slide']} if 'slide' in r else {})))
    (folder/'inference.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),'utf8')

    save_csv(report, folder/'inference.csv')


def decision_source(v):
    """Explain the terminal decision path. Pending rows have no assumed grade."""
    if v['grade']=='UNCERTAIN':
        return '待核，未计分'
    if v.get('view')=='handcam':
        return '实体手元复查 · '+decision_source({k:value for k,value in v.items() if k!='view'})
    if v.get('strip_method')=='too_late':return '滑尾灰条 · 多帧 TOO LATE'
    if v.get('strip_method')=='printed_grade':return '滑尾快慢条 · 多帧等级小字'
    if v.get('strip_method')=='center_strip':return '滑尾快慢字 · 双取景判定条'
    method=v.get('source') or ('delayed' if v.get('late_miss') else 'detector')
    return {
        'optical_green':'同键晚绿 · 前一黄灯结束后独立的绿色反馈与 LATE',
        'optical_pink':'粉色反馈 · 按键灯、方向与多帧等级一致',
        'optical_arrival':'隐字星尾 · 独立到达与消退',
        'optical_tail':'星尾 · 独立末段与连续等级字',
        'r16_late':'R16 TOUCH 延迟 MISS', 'ai_pending':'AI 关键帧复核', 'r8_g11':'R8 G11 多帧补判', 'detector':'判定字样', 'delayed':'延迟 MISS', 'sequence':'连续帧判定字样',
        'word_track':'多帧文字框与字形', 'feedback':'判定线与按键灯', 'contact':'接触反馈', 'motion':'击打动作与反馈',
        'rim':'外圈反馈', 'arrival':'到达判定线', 'strip':'滑尾判定条',
        'early_strip':'提前滑尾判定条', 'native':'原片判定字样', 'branch_strip':'分支滑尾判定条',
        'bloom':'命中特效', 'impact':'击打时序', 'pad_word':'TOUCH 延迟判定字 · 双取景多帧核对',
    }.get(method,'时序判定')


def save_csv(report, path):
    """Retain the original nine columns, then distinguish onset from sampled evidence."""
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        table=csv.writer(out)
        table.writerow(['Note','谱面判定时刻（秒）','类型','区域或键位','网络判定','选中帧（秒）','该帧置信度','计入掉分','待核原因',
                        '反馈起点（秒）','快慢','模型证据','判定来源'])
        for row in report['rows']:
            v=row['decision']
            t=v.get('evidence_time',row['times'][v['frame']-1] if 'frame' in v else '')
            pending=v['grade']=='UNCERTAIN'
            loss='' if pending else int(calibrate.row_loss(row,v['grade']))
            table.writerow([row['noteId'],round(row['q'],4),row['kind'],row['position'],v['grade'],t,v.get('score',''),loss,
                            v.get('reason',''),v.get('onset',''),v.get('direction',''),decision_source(v),
                            '仍待核' if pending and row.get('ai_review') else '本机模型待核' if pending else 'AI 关键帧复核' if v.get('source')=='ai_pending' else '本机星星判定条复查' if v.get('strip_method')
                            else '本机多帧交叉核对' if v.get('source') in ('optical_pink','optical_tail','optical_green','optical_arrival')
                            else '本机 R16 延迟 MISS' if v.get('source')=='r16_late'
                            else '本机 R8 多帧补判' if v.get('source')=='r8_g11' else '本机 ONNX 自动判定'])
